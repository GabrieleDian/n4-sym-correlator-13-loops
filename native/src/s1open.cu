// gpu_rewrite GR-2: the standard sweep 1 of P(L) OPENED (GR2_PREREG.md): GR-1's replay (round-0 keys, the drivers'
// survey, the new keys), then one representative per new key, its host rebuilt by pinch_embed (the image, or H0),
// GR-0's open / canon / dedup, both ORACLEs (oracle() per member, and the flat one) on every distinct member, and the
// members' dataset indices.
//
//   s1open <g3dir> <drvdir> <L> <outdir> [--repeats=3]
// <g3dir>: prev.rec / prev.val, cur.rec / cur.idx (g3_prep.py); <drvdir>: drv.rec / drv.val (gr1_prep.py).
// Writes <outdir>/: summary.json, fibres.bin (per fibre: rep pair int64, mode u8, sym u16), slots.bin (fibre, member,
// |Aut(F,DT)| int32), members.bin (status u8, flags u8, nimg u16, value int32, code 192 B), member_idx.bin (int64).
#include "survey.h"
#include "oracle_flat.h"
#include <algorithm>

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage: s1open <g3dir> <drvdir> <L> <outdir> [--repeats=N]\n"); return 2; }
    std::string gdir = argv[1], ddir = argv[2], out = argv[4];
    int L = atoi(argv[3]), reps = 3;
    for (int a = 5; a < argc; a++) { std::string s = argv[a]; if (s.rfind("--repeats=", 0) == 0) reps = atoi(s.c_str() + 10); }
    const int hmode = HASH_MURMUR3;
    mkdir_p(out);
    std::vector<uint8_t> h_prev = slurp(gdir + "/prev.rec"), h_pval = slurp(gdir + "/prev.val"), h_drv = slurp(ddir + "/drv.rec");
    long NP = h_prev.size() / REC, ND = h_drv.size() / REC;
    device_vector<ull> cnt(NERR, 0);
    device_vector<int> collide(1, 0);
    device_vector<uint8_t> prev(h_prev.begin(), h_prev.end()), drec(h_drv.begin(), h_drv.end());
    device_vector<int32_t> pval((int32_t *)h_pval.data(), (int32_t *)h_pval.data() + NP);
    std::vector<double> T; std::vector<std::string> TN;
    pl_sync();
    double t0 = pl_now(), ts = t0;
    auto stage = [&](const char *name) { pl_sync(); double t = pl_now(); T.push_back(t - ts); TN.push_back(name); ts = t; };

    // ---- GR-1: round-0 keys, the survey, the new keys
    Canonical pc;
    canon_records(prev, NP, hmode, true, pc, cnt, E_PREV_REC, E_PREV_AUT);
    Table LT;
    build_table(pc, pval, LT, cnt, collide);
    Fibres F0;
    cusp_fibres(prev, pc, F0, cnt);
    KeySet R0;
    long r0_distinct = 0;
    {
        device_vector<uint8_t> k; device_vector<uint64_t> a, b; device_vector<uint16_t> au;
        r0_keys(prev, pc, F0, hmode, k, a, b, au, cnt);
        build_keyset(k, a, b, F0.n, R0, collide, &r0_distinct);
    }
    Canonical dc;
    canon_records(drec, ND, hmode, true, dc, cnt, E_PREV_REC, E_PREV_AUT);
    Survey S;
    survey(drec, dc, L, hmode, S, cnt, false);
    long NPR = S.np;
    device_vector<uint8_t> isnew(NPR);
    {
        const uint8_t *c = RAW(S.cls), *k = RAW(S.key); const uint64_t *a = RAW(S.h1), *b = RAW(S.h2);
        const uint64_t *ra = RAW(R0.h1), *rb = RAW(R0.h2); const uint8_t *rk = RAW(R0.key); long rn = R0.n; uint8_t *nw = RAW(isnew);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NPR), [=] HD (long p) {
            nw[p] = pc_keyable(c[p]) && !keyset_find(ra, rb, rk, rn, k + p * CODE, a[p], b[p]); });
    }
    long npnew = thrust::count(isnew.begin(), isnew.end(), (uint8_t)1);
    device_vector<long> sel(npnew);
    thrust::copy_if(counting_iterator<long>(0), counting_iterator<long>(NPR), isnew.begin(), sel.begin(),
                    [] HD (uint8_t f) { return f == 1; });
    KeySet NK;
    long NF = 0;
    {
        device_vector<uint64_t> nh1(npnew), nh2(npnew);
        device_vector<uint8_t> nkey((size_t)npnew * CODE);
        thrust::gather(sel.begin(), sel.end(), S.h1.begin(), nh1.begin());
        thrust::gather(sel.begin(), sel.end(), S.h2.begin(), nh2.begin());
        const long *sl = RAW(sel); const uint8_t *s = RAW(S.key); uint8_t *d = RAW(nkey);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(npnew), [=] HD (long i) {
            for (int k = 0; k < CODE; k++) d[i * CODE + k] = s[sl[i] * CODE + k]; });
        build_keyset(nkey, nh1, nh2, npnew, NK, collide, &NF);
    }
    // one representative pair per distinct new key: the first entry of each key group in the sorted set
    device_vector<long> repp(NF);
    {
        device_vector<uint8_t> first(npnew);
        const uint64_t *a = RAW(NK.h1), *b = RAW(NK.h2); const uint8_t *k = RAW(NK.key); uint8_t *fs = RAW(first);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(npnew), [=] HD (long i) {
            int f = i == 0 || a[i] != a[i - 1] || b[i] != b[i - 1];
            if (!f) { int same = 1; for (int t = 0; t < CODE && same; t++) same = k[i * CODE + t] == k[(i - 1) * CODE + t]; f = !same; }
            fs[i] = (uint8_t)f; });
        device_vector<long> fpos(NF);
        thrust::copy_if(counting_iterator<long>(0), counting_iterator<long>(npnew), first.begin(), fpos.begin(),
                        [] HD (uint8_t f) { return f == 1; });
        const long *fp = RAW(fpos), *src = RAW(NK.src), *sl = RAW(sel); long *rp = RAW(repp);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NF), [=] HD (long f) { rp[f] = sl[src[fp[f]]]; });
    }
    stage("GR-1: round-0 keys, survey, new keys");
    // ---- the fibres of the new keys: hosts rebuilt from the representatives
    Fibres F;
    F.n = NF;
    F.host.resize(NF); F.u.resize(NF); F.w1.resize(NF); F.w2.resize(NF); F.mode.resize(NF); F.kind.assign(NF, 0); F.sym.resize(NF);
    device_vector<uint8_t> hrec((size_t)NF * REC);
    {
        const long *rp = RAW(repp); const int *dv = RAW(S.drv); const uint8_t *pu = RAW(S.u), *pv = RAW(S.v), *pa = RAW(S.w1),
            *pb = RAW(S.w2), *r = RAW(drec); const uint16_t *ia = RAW(S.imgaut);
        int *ho = RAW(F.host); uint8_t *fu = RAW(F.u), *fa = RAW(F.w1), *fb = RAW(F.w2), *md = RAW(F.mode), *hr = RAW(hrec);
        uint16_t *sy = RAW(F.sym); ull *ec = RAW(cnt); int LL = L;
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NF), [=] HD (long f) {
            long p = rp[f];
            FG Fd; fg_from_rec(r + (long)dv[p] * REC, Fd);
            FG H, I; int apex = 0, a = 0, b = 0;
            int c = pinch_embed(Fd, pu[p], pv[p], pa[p], pb[p], H, I, apex, a, b);
            if (!pc_keyable(c)) { bump(ec, E_HOST_REC); for (int t = 0; t < REC; t++) hr[f * REC + t] = 0; }
            else rec_from_fg(c == PC_DIRECT ? I : H, hr + f * REC, LL - 1);
            ho[f] = (int)f; fu[f] = apex; fa[f] = a < b ? a : b; fb[f] = a < b ? b : a; md[f] = c == PC_H0 ? 1 : 0; sy[f] = ia[p]; });
    }
    Cands C;
    open_fibres(hrec, F, L, C, cnt);
    CandKeys K;
    canon_cands(C, hmode, K, cnt);
    Slots SL;
    dedup(C, K, SL, collide);
    stage("open: hosts, splits, canon, dedup");
    long NM = SL.nm;
    // ---- the four ORACLE variants (GR-2b), repeated for the timing: per member (oracle(), G-3's), per member lean,
    // flat (GR-2's), flat lean (the lean per-image path); members.bin is written from flat lean
    Members Mref, Mml, Mfo, Mflat;
    std::vector<double> t_ref, t_ml, t_fo, t_flat;
    FlatOracleTimes ft, fto;
    long ninst = 0;
    for (int r = 0; r < reps; r++) {
        pl_sync(); double a = pl_now();
        oracle_members(C, SL, LT, hmode, Mref);
        pl_sync(); t_ref.push_back(pl_now() - a);
        a = pl_now();
        oracle_members_lean(C.rec, SL.mrep, NM, LT, hmode, Mml);
        pl_sync(); t_ml.push_back(pl_now() - a);
        a = pl_now();
        oracle_flat(C.rec, SL.mrep, NM, LT, hmode, Mfo, fto, &ninst, 0);
        pl_sync(); t_fo.push_back(pl_now() - a);
        a = pl_now();
        oracle_flat(C.rec, SL.mrep, NM, LT, hmode, Mflat, ft, &ninst, 1);
        pl_sync(); t_flat.push_back(pl_now() - a);
    }
    double total = pl_now() - t0;
    auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    // ---- every variant == per member (oracle()), member by member
    thrust::host_vector<uint8_t> s1 = Mref.stat, s2 = Mflat.stat; thrust::host_vector<int32_t> v1 = Mref.val, v2 = Mflat.val;
    thrust::host_vector<int> f1 = Mref.flags, f2 = Mflat.flags, n1 = Mref.nimg, n2 = Mflat.nimg;
    long mism = 0, flagged = 0, stat[4] = {0, 0, 0, 0}, mism_v[3] = {0, 0, 0};
    const Members *vars[3] = {&Mml, &Mfo, &Mflat};
    for (int q = 0; q < 3; q++) {
        thrust::host_vector<uint8_t> sq = vars[q]->stat; thrust::host_vector<int32_t> vq = vars[q]->val;
        thrust::host_vector<int> fq = vars[q]->flags, nq = vars[q]->nimg;
        for (long m = 0; m < NM; m++) mism_v[q] += s1[m] != sq[m] || v1[m] != vq[m] || f1[m] != fq[m] || n1[m] != nq[m];
    }
    mism = mism_v[0] + mism_v[1] + mism_v[2];
    for (long m = 0; m < NM; m++) {
        flagged += f2[m] != 0 || f1[m] != 0;
        stat[s2[m]]++;
    }
    // ---- outputs
    {
        thrust::host_vector<long> rp = repp; thrust::host_vector<uint8_t> md = F.mode, kd = F.kind; thrust::host_vector<uint16_t> sy = F.sym;
        std::vector<uint8_t> buf(NF * 12, 0);
        for (long f = 0; f < NF; f++) { memcpy(&buf[f * 12], &rp[f], 8); buf[f * 12 + 8] = md[f]; buf[f * 12 + 9] = kd[f]; memcpy(&buf[f * 12 + 10], &sy[f], 2); }
        write_file(out + "/fibres.bin", buf.data(), buf.size());
    }
    {
        device_vector<int> sfib(SL.ns), sda(SL.ns);
        thrust::gather(SL.slot_c.begin(), SL.slot_c.end(), C.fib.begin(), sfib.begin());
        thrust::gather(SL.slot_c.begin(), SL.slot_c.end(), K.dtaut.begin(), sda.begin());
        thrust::host_vector<int> a = sfib, b = SL.slot_m, c = sda;
        std::vector<int> buf(SL.ns * 3);
        for (long i = 0; i < SL.ns; i++) { buf[3 * i] = a[i]; buf[3 * i + 1] = b[i]; buf[3 * i + 2] = c[i]; }
        write_file(out + "/slots.bin", buf.data(), buf.size() * 4);
    }
    {
        thrust::host_vector<long> rep = SL.mrep; thrust::host_vector<uint8_t> cc = K.code;
        std::vector<uint8_t> buf(NM * (8 + CODE));
        for (long m = 0; m < NM; m++) {
            uint8_t *p = &buf[m * (8 + CODE)];
            p[0] = s2[m]; p[1] = (uint8_t)f2[m]; uint16_t ni = (uint16_t)n2[m]; memcpy(p + 2, &ni, 2); memcpy(p + 4, &v2[m], 4);
            memcpy(p + 8, &cc[(size_t)rep[m] * CODE], CODE);
        }
        write_file(out + "/members.bin", buf.data(), buf.size());
    }
    // ---- validation: each member's loop-L dataset index (not timed)
    long miss = 0;
    {
        std::vector<uint8_t> h_cur = slurp(gdir + "/cur.rec"), h_cidx = slurp(gdir + "/cur.idx");
        long NCUR = h_cur.size() / REC;
        device_vector<uint8_t> cur(h_cur.begin(), h_cur.end());
        Canonical cc;
        canon_records(cur, NCUR, hmode, false, cc, cnt, E_VAL_REC, E_VAL_REC);
        device_vector<int32_t> sidx(NCUR);
        thrust::sequence(sidx.begin(), sidx.end());
        Table KT;
        device_vector<int> col2(1, 0);
        build_table(cc, sidx, KT, cnt, col2);
        device_vector<int32_t> midx(NM);
        const long *rep = RAW(SL.mrep); const uint8_t *code = RAW(K.code); int32_t *mi = RAW(midx); Lookup KL = KT.view(); int hm = hmode;
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NM), [=] HD (long m) {
            int32_t v = -1; if (!lookup(KL, code + rep[m] * CODE, hm, &v)) v = -1; mi[m] = v; });
        thrust::host_vector<int32_t> hm2 = midx;
        std::vector<int64_t> pidx((int64_t *)h_cidx.data(), (int64_t *)h_cidx.data() + NCUR), outidx(NM);
        for (long m = 0; m < NM; m++) { outidx[m] = hm2[m] >= 0 ? pidx[hm2[m]] : -1; miss += hm2[m] < 0; }
        write_file(out + "/member_idx.bin", outidx.data(), NM * 8);
    }
    long ninvalid = thrust::count(C.valid.begin(), C.valid.end(), (uint8_t)0);
    thrust::host_vector<uint8_t> hk = F.kind;
    long kinds[5] = {0, 0, 0, 0, 0};
    for (long f = 0; f < NF; f++) kinds[hk[f] <= 3 ? hk[f] : 4]++;
    thrust::host_vector<ull> hc = cnt; thrust::host_vector<int> hcol = collide;
    FILE *js = open_or_die(out + "/summary.json", "w");
    fprintf(js, "{\n \"backend\": \"%s\", \"L\": %d, \"drivers\": %ld, \"pairs\": %ld, \"r0_keys\": %ld, \"new_pairs\": %ld, "
                "\"fibres\": %ld, \"candidates\": %ld, \"invalid_candidates\": %ld, \"slots\": %ld, \"members\": %ld, "
                "\"members_not_in_dataset\": %ld, \"square_instances\": %ld,\n", BACKEND, L, ND, NPR, r0_distinct, npnew, NF,
            C.n, ninvalid, SL.ns, NM, miss, ninst);
    fprintf(js, " \"fibre_kind\": {\"embed\": %ld, \"fcchord\": %ld, \"h0_not_3connected\": %ld, \"h0\": %ld, \"error\": %ld},\n",
            kinds[0], kinds[1], kinds[2], kinds[3], kinds[4]);
    fprintf(js, " \"oracle_status\": {\"unknown\": %ld, \"zero\": %ld, \"inherit0\": %ld, \"inherit_nonzero\": %ld}, "
                "\"oracle_flagged_members\": %ld, \"flat_vs_per_member_mismatches\": %ld,\n", stat[0], stat[1], stat[2], stat[3], flagged, mism);
    auto arr = [&](const char *name, const std::vector<double> &t) {
        fprintf(js, "\"%s\": [", name);
        for (size_t k = 0; k < t.size(); k++) fprintf(js, "%.4f%s", t[k], k + 1 < t.size() ? ", " : "");
        fprintf(js, "], ");
    };
    fprintf(js, " \"variant_mismatches_vs_per_member\": {\"per_member_lean\": %ld, \"flat\": %ld, \"flat_lean\": %ld},\n",
            mism_v[0], mism_v[1], mism_v[2]);
    fprintf(js, " \"oracle_seconds\": {");
    arr("per_member", t_ref); arr("per_member_lean", t_ml); arr("flat_old", t_fo); arr("flat", t_flat);
    fprintf(js, "\"per_member_median\": %.4f, \"per_member_lean_median\": %.4f, \"flat_old_median\": %.4f, "
                "\"flat_median\": %.4f, \"flat_last_stages\": {\"count\": %.4f, \"fill\": %.4f, \"images\": %.4f, "
                "\"reduce\": %.4f}},\n", median(t_ref), median(t_ml), median(t_fo), median(t_flat), ft.count, ft.fill,
            ft.images, ft.reduce);
    fprintf(js, " \"hash_collisions\": %d, \"errors\": [", hcol[0]);
    for (int k = 0; k < NERR; k++) fprintf(js, "%llu%s", hc[k], k < NERR - 1 ? ", " : "");
    fprintf(js, "],\n \"seconds_total\": %.4f, \"stages\": {", total);
    for (size_t k = 0; k < T.size(); k++) fprintf(js, "\"%s\": %.4f%s", TN[k].c_str(), T[k], k + 1 < T.size() ? ", " : "");
    fprintf(js, "}\n}\n");
    fclose(js);
    printf("%s L=%d: new keys -> fibres %ld, candidates %ld, slots %ld, members %ld (%ld not in the dataset) | ORACLE medians "
           "of %d: per member %.4f s, per member lean %.4f s, flat %.4f s, flat lean %.4f s | mismatches %ld + %ld + %ld, %ld flagged "
           "| %.2f s\n", BACKEND, L, NF, C.n, SL.ns, NM, miss, reps, median(t_ref), median(t_ml), median(t_fo), median(t_flat),
           mism_v[0], mism_v[1], mism_v[2], flagged, total);
    for (size_t k = 0; k < T.size(); k++) printf("  %-40s %.4f s\n", TN[k].c_str(), T[k]);
    return 0;
}
