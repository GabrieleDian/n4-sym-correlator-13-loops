// gpu_rewrite GR-0: P(L)'s round 0 as one bulk round, from the reusable stages of bulk.h (G-3's round0.cu rebuilt;
// GR0_PREREG.md). One source, two builds (bulk.h).
//
//   round0 <indir> <L> <outdir> [validate] [--hash=murmur3|legacy]
//   round0 selftest
// <indir> holds g3_prep.py's inputs: prev.rec / prev.val / prev.idx (the nonzero loop-(L-1) graphs: 192-byte records,
// V = 2^16 c, packed indices) and, for validation only, cur.rec / cur.idx. Writes <outdir>/: summary.json, fibres.bin,
// slots.bin, members.bin, exact.txt and (validate) member_idx.bin, in G-3's formats. The timed section runs from
// prev.rec resident in device memory to the determined values in device memory (G-3's definition).
#include "bulk.h"

static int selftest();

int main(int argc, char **argv)
{
    if (argc >= 2 && std::string(argv[1]) == "selftest") return selftest();
    if (argc < 4) { fprintf(stderr, "usage: round0 <indir> <L> <outdir> [validate] [--hash=murmur3|legacy] | round0 selftest\n"); return 2; }
    std::string dir = argv[1], out = argv[3];
    int L = atoi(argv[2]);
    bool validate = false;
    int hmode = HASH_MURMUR3;
    for (int a = 4; a < argc; a++) {
        std::string s = argv[a];
        if (s == "validate") validate = true;
        else if (s == "--hash=legacy") hmode = HASH_LEGACY;
        else if (s == "--hash=murmur3") hmode = HASH_MURMUR3;
        else { fprintf(stderr, "unknown argument %s\n", s.c_str()); return 2; }
    }
    mkdir_p(out);
    std::vector<uint8_t> h_prev = slurp(dir + "/prev.rec"), h_pval = slurp(dir + "/prev.val");
    long NP = h_prev.size() / REC;
    std::vector<double> T; std::vector<std::string> TN;
    device_vector<ull> cnt(NERR, 0);
    device_vector<int> collide(1, 0);

    device_vector<uint8_t> prev(h_prev.begin(), h_prev.end());
    device_vector<int32_t> pval((int32_t *)h_pval.data(), (int32_t *)h_pval.data() + NP);
    pl_sync();
    double t0 = pl_now(), ts = t0;
    auto stage = [&](const char *name) { pl_sync(); double t = pl_now(); T.push_back(t - ts); TN.push_back(name); ts = t; };

    Canonical pc;
    canon_records(prev, NP, hmode, true, pc, cnt, E_PREV_REC, E_PREV_AUT);
    Table LT;
    build_table(pc, pval, LT, cnt, collide);
    stage("S1 canon loop L-1 + lookup table");
    Fibres F;
    cusp_fibres(prev, pc, F, cnt);
    stage("S2 cusp orbits");
    Cands C;
    open_fibres(prev, F, L, C, cnt);
    stage("S3 split candidates");
    CandKeys K;
    canon_cands(C, hmode, K, cnt);
    stage("S4 canon candidates");
    Slots S;
    dedup(C, K, S, collide);
    stage("S5+S6 per-fibre dedup + distinct members");
    Members M;
    oracle_members(C, S, LT, hmode, M);
    stage("S7 ORACLE");
    EqSys E;
    build_equations(F, C, K, S, pval, E);
    stage("S8 equations");
    M.known.resize(M.n); M.detr.assign(M.n, 0);
    { const uint8_t *st = RAW(M.stat); uint8_t *kn = RAW(M.known);
      thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(M.n), [=] HD (long m) { kn[m] = st[m] != 0; }); }
    FixStats fx = fixpoint(E, M.n, M.known, M.val, M.detr);
    stage("S9 fixpoint");
    double total = pl_now() - t0;

    // ---------------- outputs (not timed)
    long NF = F.n, NC = C.n, NS = S.ns, NM = S.nm;
    long ninvalid = thrust::count(C.valid.begin(), C.valid.end(), (uint8_t)0);
    thrust::host_vector<ull> hc = cnt;
    thrust::host_vector<uint8_t> hkind = F.kind, hstat = M.stat, hknown = M.known, hdetr = M.detr;
    thrust::host_vector<int> hflags = M.flags;
    long kinds[5] = {0, 0, 0, 0, 0}, stat[4] = {0, 0, 0, 0}, flagc[5] = {0}, unval = 0;
    for (long f = 0; f < NF; f++) kinds[hkind[f] <= 3 ? hkind[f] : 4]++;
    for (long m = 0; m < NM; m++) { stat[hstat[m]]++; for (int b = 0; b < 5; b++) flagc[b] += (hflags[m] >> b) & 1;
                                    unval += !hknown[m]; }
    thrust::host_vector<int> hcol = collide;
    FILE *js = open_or_die(out + "/summary.json", "w");
    fprintf(js, "{\n \"backend\": \"%s\", \"hash\": \"%s\", \"L\": %d, \"prev_graphs\": %ld, \"fibres\": %ld, \"candidates\": %ld, "
                "\"invalid_candidates\": %ld, \"slots\": %ld, \"members\": %ld,\n", BACKEND,
            hmode == HASH_LEGACY ? "legacy" : "murmur3", L, NP, NF, NC, ninvalid, NS, NM);
    fprintf(js, " \"fibre_kind\": {\"embed\": %ld, \"fcchord\": %ld, \"h0_not_3connected\": %ld, \"h0\": %ld, \"error\": %ld},\n",
            kinds[0], kinds[1], kinds[2], kinds[3], kinds[4]);
    fprintf(js, " \"oracle_status\": {\"unknown\": %ld, \"zero\": %ld, \"inherit0\": %ld, \"inherit_nonzero\": %ld},\n",
            stat[0], stat[1], stat[2], stat[3]);
    fprintf(js, " \"oracle_flags\": {\"descent_conflict\": %ld, \"inherit_zero_conflict\": %ld, \"face_rule_fallback\": %ld, "
                "\"aut_overflow\": %ld, \"bound\": %ld},\n", flagc[0], flagc[1], flagc[2], flagc[3], flagc[4]);
    fprintf(js, " \"fixpoint\": {\"passes\": %d, \"determined\": %ld, \"unvalued_members\": %ld, \"guard_equations\": %ld, "
                "\"overflow_equations\": %ld, \"residue_equations\": %ld, \"proposal_conflict\": %d, \"unbalanced_equations\": %ld, "
                "\"host_handoff_members\": %ld, \"exact_side_members\": %ld, \"host_unbalanced\": %ld},\n",
            fx.passes, fx.determined, unval, fx.guard_equations, fx.overflow_equations, fx.residue_equations,
            fx.proposal_conflict, fx.unbalanced, fx.host_handoff_members, fx.exact_side_members, fx.host_unbalanced);
    fprintf(js, " \"hash_collisions\": %d, \"errors\": [", hcol[0]);
    for (int k = 0; k < NERR; k++) fprintf(js, "%llu%s", hc[k], k < NERR - 1 ? ", " : "");
    fprintf(js, "],\n \"seconds_total\": %.4f, \"stages\": {", total);
    for (size_t k = 0; k < T.size(); k++) fprintf(js, "\"%s\": %.4f%s", TN[k].c_str(), T[k], k + 1 < T.size() ? ", " : "");
    fprintf(js, "}\n}\n");
    fclose(js);
    {
        FILE *f = open_or_die(out + "/exact.txt", "w");
        for (auto &p : fx.exact_side) fprintf(f, "%ld %s\n", p.first, p.second.c_str());
        fclose(f);
    }
    // fibres: host graph (local index), apex, wings, sym, kind
    {
        thrust::host_vector<int> a = F.host; thrust::host_vector<uint8_t> b = F.u, c = F.w1, d = F.w2; thrust::host_vector<uint16_t> e = F.sym;
        std::vector<uint8_t> buf(NF * 10);
        for (long f = 0; f < NF; f++) {
            memcpy(&buf[f * 10], &a[f], 4); buf[f * 10 + 4] = b[f]; buf[f * 10 + 5] = c[f]; buf[f * 10 + 6] = d[f];
            memcpy(&buf[f * 10 + 7], &e[f], 2); buf[f * 10 + 9] = hkind[f];
        }
        write_file(out + "/fibres.bin", buf.data(), buf.size());
    }
    // slots: fibre, member, |Aut(F, DT)|
    {
        device_vector<int> sfib(NS);
        thrust::gather(S.slot_c.begin(), S.slot_c.end(), C.fib.begin(), sfib.begin());
        thrust::host_vector<int> a = sfib, b = S.slot_m, c = E.den;
        std::vector<int> buf(NS * 3);
        for (long i = 0; i < NS; i++) { buf[3 * i] = a[i]; buf[3 * i + 1] = b[i]; buf[3 * i + 2] = c[i]; }
        write_file(out + "/slots.bin", buf.data(), buf.size() * 4);
    }
    // members: status, known, determination pass, value, and the member's code (in member-id order)
    {
        thrust::host_vector<int32_t> v = M.val; thrust::host_vector<long> rep = S.mrep; thrust::host_vector<uint8_t> cc = K.code;
        std::vector<uint8_t> buf(NM * (8 + CODE));
        for (long m = 0; m < NM; m++) {
            uint8_t *p = &buf[m * (8 + CODE)];
            p[0] = hstat[m]; p[1] = hknown[m]; p[2] = hdetr[m]; p[3] = 0; memcpy(p + 4, &v[m], 4);
            memcpy(p + 8, &cc[(size_t)rep[m] * CODE], CODE);
        }
        write_file(out + "/members.bin", buf.data(), buf.size());
    }
    printf("%s (%s) L=%d prev=%ld fibres=%ld candidates=%ld slots=%ld members=%ld | determined %ld in %d passes, "
           "unvalued %ld | total %.3f s\n", BACKEND, hmode == HASH_LEGACY ? "legacy" : "murmur3", L, NP, NF, NC, NS, NM,
           fx.determined, fx.passes, unval, total);
    for (size_t k = 0; k < T.size(); k++) printf("  %-44s %.4f s\n", TN[k].c_str(), T[k]);

    // ---------------- validation: each member's loop-L dataset index, by its code (not timed)
    if (validate) {
        std::vector<uint8_t> h_cur = slurp(dir + "/cur.rec"), h_cidx = slurp(dir + "/cur.idx");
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
        {
            const long *rep = RAW(S.mrep); const uint8_t *code = RAW(K.code); int32_t *mi = RAW(midx); Lookup KL = KT.view();
            int hm = hmode;
            thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(NM), [=] HD (long m) {
                int32_t v = -1; if (!lookup(KL, code + rep[m] * CODE, hm, &v)) v = -1; mi[m] = v; });
        }
        thrust::host_vector<int32_t> hm = midx;
        std::vector<int64_t> pidx((int64_t *)h_cidx.data(), (int64_t *)h_cidx.data() + NCUR);
        std::vector<int64_t> outidx(NM);
        long miss = 0;
        for (long m = 0; m < NM; m++) { outidx[m] = hm[m] >= 0 ? pidx[hm[m]] : -1; miss += hm[m] < 0; }
        write_file(out + "/member_idx.bin", outidx.data(), NM * 8);
        thrust::host_vector<int> hc2 = col2;
        thrust::host_vector<ull> hcv = cnt;
        printf("  validation: %ld members, %ld not found among the %ld 3-connected loop-%d graphs "
               "(table collisions %d, duplicate codes %llu)\n", NM, miss, NCUR, L, hc2[0], hcv[E_TABLE_DUP]);
    }
    return 0;
}

// ---------------------------------------------------------------- the guard selftest through the real fixpoint
// Synthetic systems run through fixpoint() (device passes + the exact host hand-off): G-3's five subst() cases, an
// lcm overflow, and a chained guard (3x = 1, then x + y = 1). Every value must come out exact.
struct SynthEq { std::vector<int> mem, den; int64_t rhsV; int rden; };

static int run_synth(const char *name, int NM, const std::vector<SynthEq> &eqs, const std::map<int, int32_t> &known0,
                     const std::map<int, std::string> &want)
{
    std::vector<long> off = {0}; std::vector<int> mem, den, rden; std::vector<int64_t> rhs; std::vector<uint8_t> skip;
    for (auto &e : eqs) { for (size_t t = 0; t < e.mem.size(); t++) { mem.push_back(e.mem[t]); den.push_back(e.den[t]); }
                          off.push_back(mem.size()); rhs.push_back(e.rhsV); rden.push_back(e.rden); skip.push_back(0); }
    EqSys E;
    E.ne = eqs.size();
    E.off = device_vector<long>(off.begin(), off.end()); E.mem = device_vector<int>(mem.begin(), mem.end());
    E.den = device_vector<int>(den.begin(), den.end()); E.rhsV = device_vector<int64_t>(rhs.begin(), rhs.end());
    E.rden = device_vector<int>(rden.begin(), rden.end()); E.skip = device_vector<uint8_t>(skip.begin(), skip.end());
    std::vector<uint8_t> kn(NM, 0); std::vector<int32_t> mv(NM, 0);
    for (auto &p : known0) { kn[p.first] = 1; mv[p.first] = p.second; }
    device_vector<uint8_t> known(kn.begin(), kn.end()), detr(NM, 0);
    device_vector<int32_t> mval(mv.begin(), mv.end());
    FixStats st = fixpoint(E, NM, known, mval, detr);
    thrust::host_vector<uint8_t> hk = known; thrust::host_vector<int32_t> hv = mval;
    std::map<int, std::string> got;
    for (int m = 0; m < NM; m++) if (hk[m]) got[m] = rat_str(Rat(hv[m], 65536));
    for (auto &p : st.exact_side) got[(int)p.first] = p.second;
    bool ok = got == want && st.host_unbalanced == 0 && st.unbalanced == 0;
    printf("selftest %-62s guards %ld overflow %ld handoff %ld exact-side %ld ->", name, st.guard_equations,
           st.overflow_equations, st.host_handoff_members, st.exact_side_members);
    for (auto &p : got) printf(" x%d=%s", p.first, p.second.c_str());
    printf("  %s\n", ok ? "ok" : "UNEXPECTED");
    return ok ? 0 : 1;
}

static int selftest()
{
    const int64_t S = 65536;
    int bad = 0;
    bad += run_synth("exact: 2 x = 3/2", 1, {{{0}, {1}, 3 * S / 2, 2}}, {}, {{0, "3/4"}});
    bad += run_synth("exact with a valued member: x + 2 y = 1, y + y = 1/4", 2,
                     {{{0, 1, 1}, {1, 1, 1}, S, 1}, {{1, 1}, {1, 1}, S / 4, 1}}, {}, {{0, "3/4"}, {1, "1/8"}});
    bad += run_synth("a repeated member: x + x = 1", 1, {{{0, 0}, {1, 1}, S, 1}}, {}, {{0, "1/2"}});
    bad += run_synth("inexact -> hand-off: 3 x = 1", 1, {{{0}, {1}, S, 3}}, {}, {{0, "1/3"}});
    bad += run_synth("out of range -> hand-off: x = 2^24 (rhs 2^40 / 2^16)", 1, {{{0}, {1}, (int64_t)1 << 40, 1}}, {},
                     {{0, "16777216"}});
    bad += run_synth("lcm overflow -> hand-off: sum_i y / p_i = 0 (6 primes ~1e6), x = 1/2", 2,
                     {{{1, 1, 1, 1, 1, 1}, {1000003, 1000033, 1000037, 1000039, 1000081, 1000099}, 0, 1},
                      {{0}, {1}, S / 2, 1}}, {}, {{0, "1/2"}, {1, "0"}});
    bad += run_synth("chained: 3 x = 1, then x + y = 1", 2, {{{0}, {1}, S, 3}, {{0, 1}, {1, 1}, S, 1}}, {},
                     {{0, "1/3"}, {1, "2/3"}});
    printf("selftest: %s\n", bad ? "FAIL" : "PASS");
    return bad != 0;
}
