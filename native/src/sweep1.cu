// gpu_rewrite GR-1: the replay of the STANDARD sweep 1 of P(L) (GR1_PREREG.md): the round-0 keys (every cusp orbit of
// the nonzero loop-(L-1) graphs), the sweep-1 drivers' survey (DT orbits, the pinch on the rotation system, classes,
// keys, |Aut(image, cusp)|, contributions), each pair's membership in the round-0 keys, the new keys by kind.
//
//   sweep1 <prevdir> <drvdir> <L> <outdir>
// <prevdir>: prev.rec / prev.val (g3_prep.py); <drvdir>: drv.rec / drv.val / drv.idx (harness/gr1_prep.py).
// Writes <outdir>/: summary.json, pairs.bin (40 bytes per (driver, orbit) pair, in driver then orbit order),
// r0_counts.bin (int32 cusp-orbit count per loop-(L-1) graph).
#include "survey.h"
#include <set>

int main(int argc, char **argv)
{
    if (argc != 5) { fprintf(stderr, "usage: sweep1 <prevdir> <drvdir> <L> <outdir>\n"); return 2; }
    std::string pdir = argv[1], ddir = argv[2], out = argv[4];
    int L = atoi(argv[3]);
    const int hmode = HASH_MURMUR3;
    pl_device_init();
    mkdir_p(out);
    std::vector<uint8_t> h_prev = slurp(pdir + "/prev.rec"), h_drv = slurp(ddir + "/drv.rec"), h_dval = slurp(ddir + "/drv.val");
    long NP = h_prev.size() / REC, ND = h_drv.size() / REC;
    device_vector<ull> cnt(NERR, 0);
    device_vector<int> collide(1, 0);
    device_vector<uint8_t> prev(h_prev.begin(), h_prev.end()), drec(h_drv.begin(), h_drv.end());
    device_vector<int32_t> dval((int32_t *)h_dval.data(), (int32_t *)h_dval.data() + ND);
    std::vector<double> T; std::vector<std::string> TN;
    pl_sync();
    double t0 = pl_now(), ts = t0;
    auto stage = [&](const char *name) { pl_sync(); double t = pl_now(); T.push_back(t - ts); TN.push_back(name); ts = t; };

    // ---- the round-0 keys
    Canonical pc;
    canon_records(prev, NP, hmode, true, pc, cnt, E_PREV_REC, E_PREV_AUT);
    Fibres F0;
    cusp_fibres(prev, pc, F0, cnt);
    device_vector<uint8_t> r0key; device_vector<uint64_t> r0h1, r0h2; device_vector<uint16_t> r0aut;
    r0_keys(prev, pc, F0, hmode, r0key, r0h1, r0h2, r0aut, cnt);
    KeySet R0;
    long r0_distinct = 0;
    build_keyset(r0key, r0h1, r0h2, F0.n, R0, collide, &r0_distinct);
    stage("round-0 keys");
    // ---- the survey
    Canonical dc;
    canon_records(drec, ND, hmode, true, dc, cnt, E_PREV_REC, E_PREV_AUT);
    Survey S;
    survey(drec, dc, L, hmode, S, cnt, false);
    stage("survey (DT orbits, pinch, keys)");
    long NPR = S.np;
    device_vector<uint8_t> inr0(NPR, 0);
    {
        const uint8_t *c = RAW(S.cls), *k = RAW(S.key); const uint64_t *a = RAW(S.h1), *b = RAW(S.h2);
        const uint64_t *ra = RAW(R0.h1), *rb = RAW(R0.h2); const uint8_t *rk = RAW(R0.key); long rn = R0.n; uint8_t *ir = RAW(inr0);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NPR), [=] HD (long p) {
            ir[p] = pc_keyable(c[p]) ? (uint8_t)keyset_find(ra, rb, rk, rn, k + p * CODE, a[p], b[p]) : 0; });
    }
    // ---- the new keys: keyable pairs whose key is not a round-0 key
    device_vector<uint8_t> isnew(NPR);
    { const uint8_t *c = RAW(S.cls), *ir = RAW(inr0); uint8_t *nw = RAW(isnew);
      thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NPR), [=] HD (long p) {
          nw[p] = pc_keyable(c[p]) && !ir[p]; }); }
    long npnew = thrust::count(isnew.begin(), isnew.end(), (uint8_t)1);
    device_vector<long> sel(npnew);
    thrust::copy_if(counting_iterator<long>(0), counting_iterator<long>(NPR), isnew.begin(), sel.begin(),
                    [] HD (uint8_t f) { return f == 1; });
    device_vector<uint64_t> nh1(npnew), nh2(npnew);
    device_vector<uint8_t> nkey((size_t)npnew * CODE);
    thrust::gather(sel.begin(), sel.end(), S.h1.begin(), nh1.begin());
    thrust::gather(sel.begin(), sel.end(), S.h2.begin(), nh2.begin());
    { const long *sl = RAW(sel); const uint8_t *s = RAW(S.key); uint8_t *d = RAW(nkey);
      thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(npnew), [=] HD (long i) {
          for (int k = 0; k < CODE; k++) d[i * CODE + k] = s[sl[i] * CODE + k]; }); }
    KeySet NK;
    long new_distinct = 0;
    build_keyset(nkey, nh1, nh2, npnew, NK, collide, &new_distinct);
    long new_kind[3] = {0, 0, 0};
    {
        device_vector<int> kind1(npnew, 0), kind2(npnew, 0);
        const uint64_t *a = RAW(NK.h1), *b = RAW(NK.h2); const uint8_t *k = RAW(NK.key); int *k1 = RAW(kind1), *k2 = RAW(kind2);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(npnew), [=] HD (long i) {
            int first = i == 0 || a[i] != a[i - 1] || b[i] != b[i - 1];
            if (!first) { int same = 1; for (int t = 0; t < CODE && same; t++) same = k[i * CODE + t] == k[(i - 1) * CODE + t]; first = !same; }
            if (!first) return;
            if (k[i * CODE + KEY_KIND] == 1) k1[i] = 1; else k2[i] = 1; });
        new_kind[1] = thrust::reduce(kind1.begin(), kind1.end(), 0L);
        new_kind[2] = thrust::reduce(kind2.begin(), kind2.end(), 0L);
    }
    stage("round-0 membership + new keys");
    double total = pl_now() - t0;

    // ---- contributions v_d / sym as exact scaled integers: V_d (D / sym), D = lcm of the syms present
    thrust::host_vector<uint16_t> hsym = S.sym;
    std::set<int> syms(hsym.begin(), hsym.end());
    long long D = 1;
    for (int s : syms) { long long g = s, x = D; while (g) { long long t = x % g; x = g; g = t; } D = D / x * s; if (D > (1LL << 40)) { fprintf(stderr, "contribution scale overflow\n"); return 1; } }
    thrust::host_vector<int> hd = S.drv; thrust::host_vector<uint8_t> hu = S.u, hv = S.v, ha = S.w1, hb = S.w2, hc = S.cls, hi = inr0;
    thrust::host_vector<uint16_t> hia = S.imgaut; thrust::host_vector<uint64_t> k1 = S.h1, k2 = S.h2;
    std::vector<int32_t> hdv((int32_t *)h_dval.data(), (int32_t *)h_dval.data() + ND);
    std::vector<uint8_t> buf(NPR * 40, 0);
    long cls[10] = {0}, guard = 0;
    for (long p = 0; p < NPR; p++) {
        uint8_t *q = &buf[p * 40];
        int32_t d = hd[p];
        i128 c = (i128)hdv[d] * (D / hsym[p]);
        if (c > ((i128)1 << 62) || c < -((i128)1 << 62)) guard++;
        int64_t c64 = (int64_t)c;
        memcpy(q, &d, 4); q[4] = hu[p]; q[5] = hv[p]; q[6] = ha[p]; q[7] = hb[p];
        memcpy(q + 8, &hsym[p], 2); q[10] = hc[p]; q[11] = hi[p]; memcpy(q + 12, &hia[p], 2);
        memcpy(q + 16, &k1[p], 8); memcpy(q + 24, &k2[p], 8); memcpy(q + 32, &c64, 8);
        cls[hc[p] < 10 ? hc[p] : 9]++;
    }
    write_file(out + "/pairs.bin", buf.data(), buf.size());
    {
        thrust::host_vector<int> ho = F0.host;
        std::vector<int32_t> rc(NP, 0);
        for (long f = 0; f < F0.n; f++) rc[ho[f]]++;
        write_file(out + "/r0_counts.bin", rc.data(), rc.size() * 4);
    }
    long inr0_pairs = thrust::count(inr0.begin(), inr0.end(), (uint8_t)1);
    thrust::host_vector<ull> hcnt = cnt; thrust::host_vector<int> hcol = collide;
    FILE *js = open_or_die(out + "/summary.json", "w");
    fprintf(js, "{\n \"backend\": \"%s\", \"L\": %d, \"prev_graphs\": %ld, \"r0_fibres\": %ld, \"r0_distinct_keys\": %ld, "
                "\"drivers\": %ld, \"pairs\": %ld, \"pairs_in_r0\": %ld, \"pairs_not_r0\": %ld, \"new_keys\": %ld, "
                "\"new_keys_planar\": %ld, \"new_keys_sideways\": %ld,\n", BACKEND, L, NP, F0.n, r0_distinct, ND, NPR,
            inr0_pairs, npnew, new_distinct, new_kind[1], new_kind[2]);
    fprintf(js, " \"pair_class\": {\"direct\": %ld, \"h0\": %ld, \"double_pole\": %ld, \"disconnected\": %ld, \"planar_kappa_lt3\": %ld, "
                "\"undecided\": %ld, \"error\": %ld},\n", cls[PC_DIRECT], cls[PC_H0], cls[PC_DP], cls[PC_DISC], cls[PC_PK],
            cls[PC_UNDEC], cls[PC_ERR]);
    fprintf(js, " \"contribution_scale\": %lld, \"contribution_guard\": %ld, \"hash_collisions\": %d, \"errors\": [", D, guard, hcol[0]);
    for (int k = 0; k < NERR; k++) fprintf(js, "%llu%s", hcnt[k], k < NERR - 1 ? ", " : "");
    fprintf(js, "],\n \"seconds_total\": %.4f, \"stages\": {", total);
    for (size_t k = 0; k < T.size(); k++) fprintf(js, "\"%s\": %.4f%s", TN[k].c_str(), T[k], k + 1 < T.size() ? ", " : "");
    fprintf(js, "}\n}\n");
    fclose(js);
    printf("%s L=%d: r0 keys %ld (distinct %ld) | drivers %ld -> pairs %ld, in r0 %ld, not r0 %ld -> new keys %ld = %ld planar + "
           "%ld sideways | residue %ld | %.3f s\n", BACKEND, L, F0.n, r0_distinct, ND, NPR, inr0_pairs, npnew, new_distinct,
           new_kind[1], new_kind[2], cls[PC_DP] + cls[PC_DISC] + cls[PC_PK] + cls[PC_UNDEC] + cls[PC_ERR], total);
    for (size_t k = 0; k < T.size(); k++) printf("  %-40s %.4f s\n", TN[k].c_str(), T[k]);
    return 0;
}
