// gpu_rewrite GR-0, G0-e: the n <= 17 bounds census (GR0_PREREG.md). Every nonzero loop-12 graph (G-1's records,
// 35,503,735) is canonicalised, its cusp orbits are the L = 13 round-0 fibres, and EVERY split candidate (n = 17) is
// built and canonicalised with every bound check active; the ORACLE runs on the distinct members of every k-th
// chunk, against a lookup table of all loop-12 codes. The values are placeholders (1 = nonzero): the census is about
// shapes and bounds, not values, so ORACLE statuses are reported as decided / undecided only.
//
//   bounds <loop_12.rec> <outdir> [--chunk=100000] [--oracle-every=16] [--limit=N]
#include "bulk.h"
#include <thrust/transform_reduce.h>

struct Acc {
    long prev = 0, fibres = 0, cands = 0, invalid = 0, slots_s = 0, members_s = 0, chunks = 0, chunks_s = 0;
    long kind[5] = {0, 0, 0, 0, 0}, stat[4] = {0, 0, 0, 0}, flags[5] = {0, 0, 0, 0, 0};
    int max_prev_n = 0, max_prev_darts = 0, max_prev_nd = 0, max_raw = 0, max_prev_aut = 0, max_sym = 0;
    int max_c_n = 0, max_c_darts = 0, max_c_nd = 0, max_c_aut = 0, max_dtaut = 0, max_nimg = 0, max_cands_fibre = 0;
};

template <class F> int dmax(long n, F f)
{
    return thrust::transform_reduce(counting_iterator<long>(0), counting_iterator<long>(n), f, 0, thrust::maximum<int>());
}

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: bounds <loop_12.rec> <outdir> [--chunk=N] [--oracle-every=K] [--limit=N]\n"); return 2; }
    std::string out = argv[2];
    long chunk = 100000, every = 16, limit = 0;
    for (int a = 3; a < argc; a++) {
        std::string s = argv[a];
        if (s.rfind("--chunk=", 0) == 0) chunk = atol(s.c_str() + 8);
        else if (s.rfind("--oracle-every=", 0) == 0) every = atol(s.c_str() + 15);
        else if (s.rfind("--limit=", 0) == 0) limit = atol(s.c_str() + 8);
        else { fprintf(stderr, "unknown argument %s\n", s.c_str()); return 2; }
    }
    mkdir_p(out);
    double t0 = pl_now();
    std::vector<uint8_t> h = slurp(argv[1]);
    long NP = h.size() / REC;
    if (limit && limit < NP) NP = limit;
    const int L = 13, hmode = HASH_MURMUR3;
    device_vector<ull> cnt(NERR, 0);
    device_vector<int> collide(1, 0);
    Acc A;
    // ---- the lookup table of all loop-12 codes (values: placeholder 1)
    Table T;
    {
        device_vector<uint8_t> rec(h.begin(), h.begin() + NP * REC);
        Canonical c;
        canon_records(rec, NP, hmode, false, c, cnt, E_PREV_REC, E_PREV_AUT);
        device_vector<int32_t> one(NP, 1);
        build_table(c, one, T, cnt, collide);
    }
    pl_sync();
    double t_table = pl_now() - t0;
    printf("table: %ld loop-12 codes in %.1f s\n", NP, t_table);
    fflush(stdout);
    double t1 = pl_now();
    for (long c0 = 0; c0 < NP; c0 += chunk) {
        long n = std::min(chunk, NP - c0);
        device_vector<uint8_t> prev(h.begin() + c0 * REC, h.begin() + (c0 + n) * REC);
        Canonical pc;
        canon_records(prev, n, hmode, true, pc, cnt, E_PREV_REC, E_PREV_AUT);
        const uint8_t *pr = RAW(prev); const Canon *cn = RAW(pc.can);
        A.max_prev_n = std::max(A.max_prev_n, dmax(n, [=] HD (long i) { return (int)pr[i * REC]; }));
        A.max_prev_nd = std::max(A.max_prev_nd, dmax(n, [=] HD (long i) { return (int)pr[i * REC + 1]; }));
        A.max_prev_darts = std::max(A.max_prev_darts, dmax(n, [=] HD (long i) {
            int s = 0; for (int v = 0; v < pr[i * REC]; v++) s += pr[i * REC + 4 + v]; return s; }));
        A.max_raw = std::max(A.max_raw, dmax(n, [=] HD (long i) {
            int s = 0; for (int v = 0; v < pr[i * REC]; v++) { int d = pr[i * REC + 4 + v]; s += d * (d - 1) / 2; } return s; }));
        A.max_prev_aut = std::max(A.max_prev_aut, dmax(n, [=] HD (long i) { return cn[i].naut; }));
        Fibres F;
        cusp_fibres(prev, pc, F, cnt);
        Cands C;
        open_fibres(prev, F, L, C, cnt);
        {
            thrust::host_vector<uint8_t> hk = F.kind;
            for (long f = 0; f < F.n; f++) A.kind[hk[f] <= 3 ? hk[f] : 4]++;
            const uint16_t *sy = RAW(F.sym);
            A.max_sym = std::max(A.max_sym, dmax(F.n, [=] HD (long f) { return (int)sy[f]; }));
        }
        CandKeys K;
        canon_cands(C, hmode, K, cnt);
        const uint8_t *cr = RAW(C.rec), *cv = RAW(C.valid); const int *na = RAW(K.naut), *da = RAW(K.dtaut);
        A.max_c_n = std::max(A.max_c_n, dmax(C.n, [=] HD (long i) { return cv[i] ? (int)cr[i * REC] : 0; }));
        A.max_c_nd = std::max(A.max_c_nd, dmax(C.n, [=] HD (long i) { return cv[i] ? (int)cr[i * REC + 1] : 0; }));
        A.max_c_darts = std::max(A.max_c_darts, dmax(C.n, [=] HD (long i) {
            if (!cv[i]) return 0; int s = 0; for (int v = 0; v < cr[i * REC]; v++) s += cr[i * REC + 4 + v]; return s; }));
        A.max_c_aut = std::max(A.max_c_aut, dmax(C.n, [=] HD (long i) { return na[i]; }));
        A.max_dtaut = std::max(A.max_dtaut, dmax(C.n, [=] HD (long i) { return da[i]; }));
        A.invalid += thrust::count(C.valid.begin(), C.valid.end(), (uint8_t)0);
        A.prev += n; A.fibres += F.n; A.cands += C.n; A.chunks++;
        if (A.chunks % every == 1 || every == 1) {
            Slots S;
            dedup(C, K, S, collide);
            Members M;
            oracle_members(C, S, T, hmode, M);
            thrust::host_vector<uint8_t> hs = M.stat; thrust::host_vector<int> hf = M.flags;
            for (long m = 0; m < M.n; m++) { A.stat[hs[m]]++; for (int b = 0; b < 5; b++) A.flags[b] += (hf[m] >> b) & 1; }
            const int *ni = RAW(M.nimg);
            A.max_nimg = std::max(A.max_nimg, dmax(M.n, [=] HD (long m) { return ni[m]; }));
            A.slots_s += S.ns; A.members_s += S.nm; A.chunks_s++;
        }
        if (A.chunks % 50 == 0) {
            thrust::host_vector<ull> hc = cnt; ull es = 0; for (int k = 0; k < NERR; k++) es += hc[k];
            printf("  chunk %ld: %ld graphs, %ld fibres, %ld candidates, errors %llu, %.0f s\n", A.chunks, A.prev, A.fibres,
                   A.cands, es, pl_now() - t1);
            fflush(stdout);
        }
    }
    pl_sync();
    double t_census = pl_now() - t1;
    thrust::host_vector<ull> hc = cnt; thrust::host_vector<int> hcol = collide;
    ull errs = 0; for (int k = 0; k < NERR; k++) errs += hc[k];
    bool pass = errs == 0 && A.invalid == 0 && A.kind[4] == 0 && A.flags[3] == 0 && A.flags[4] == 0 && hcol[0] == 0
                && A.max_c_n <= 17 && A.max_c_aut <= MAXROOT && A.max_prev_aut <= MAXROOT && A.max_raw <= MAXRAW;
    FILE *js = open_or_die(out + "/bounds_" BACKEND ".json", "w");
    fprintf(js, "{\n \"backend\": \"%s\", \"L\": 13, \"loop12_graphs\": %ld, \"chunks\": %ld, \"oracle_chunks\": %ld,\n",
            BACKEND, A.prev, A.chunks, A.chunks_s);
    fprintf(js, " \"round0_fibres\": %ld, \"candidates\": %ld, \"invalid_candidates\": %ld,\n", A.fibres, A.cands, A.invalid);
    fprintf(js, " \"fibre_kind\": {\"embed\": %ld, \"fcchord\": %ld, \"h0_not_3connected\": %ld, \"h0\": %ld, \"error\": %ld},\n",
            A.kind[0], A.kind[1], A.kind[2], A.kind[3], A.kind[4]);
    fprintf(js, " \"oracle_sample\": {\"slots\": %ld, \"members\": %ld, \"undecided\": %ld, \"zero\": %ld, \"inherit0\": %ld, "
                "\"inherit_nonzero\": %ld, \"descent_conflict\": %ld, \"inherit_zero_conflict\": %ld, \"face_rule_fallback\": %ld, "
                "\"aut_overflow\": %ld, \"bound\": %ld, \"max_square_images\": %d},\n", A.slots_s, A.members_s, A.stat[0],
            A.stat[1], A.stat[2], A.stat[3], A.flags[0], A.flags[1], A.flags[2], A.flags[3], A.flags[4], A.max_nimg);
    fprintf(js, " \"maxima\": {\"loop12_n\": %d, \"loop12_darts\": %d, \"loop12_dashed\": %d, \"raw_cusps\": %d, \"loop12_aut\": %d, "
                "\"cusp_sym\": %d, \"candidate_n\": %d, \"candidate_darts\": %d, \"candidate_dashed\": %d, \"candidate_aut\": %d, "
                "\"dt_aut\": %d},\n", A.max_prev_n, A.max_prev_darts, A.max_prev_nd, A.max_raw, A.max_prev_aut, A.max_sym,
            A.max_c_n, A.max_c_darts, A.max_c_nd, A.max_c_aut, A.max_dtaut);
    fprintf(js, " \"bounds\": {\"MAXN\": %d, \"MAXE\": %d, \"MAXD\": %d, \"MAXRAW\": %d, \"MAXROOT\": %d},\n", MAXN, MAXE, MAXD, MAXRAW, MAXROOT);
    fprintf(js, " \"hash_collisions\": %d, \"errors\": [", hcol[0]);
    for (int k = 0; k < NERR; k++) fprintf(js, "%llu%s", hc[k], k < NERR - 1 ? ", " : "");
    fprintf(js, "],\n \"seconds_table\": %.1f, \"seconds_census\": %.1f, \"verdict\": \"%s\"\n}\n", t_table, t_census,
            pass ? "PASS" : "FAIL");
    fclose(js);
    printf("bounds (%s): %ld loop-12 graphs -> %ld round-0 fibres -> %ld candidates (%ld invalid); errors %llu; "
           "maxima n %d darts %d dashed %d aut %d raw cusps %d | %.0f s + %.0f s -> %s\n", BACKEND, A.prev, A.fibres, A.cands,
           A.invalid, errs, A.max_c_n, A.max_c_darts, A.max_c_nd, A.max_c_aut, A.max_raw, t_table, t_census, pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
