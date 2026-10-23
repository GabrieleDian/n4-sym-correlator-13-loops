// gpu_rewrite GR-5 (GR5_PREREG.md §5): checkpoints and resume. After every step that changes the state the run
// appends the new immutable rows to its segments (graphs.seg, opened.seg; the stream records.seg is appended as it
// goes), fsyncs them, then writes ckpt.bin -- the step to run next, the counters, every file's length, the mutable
// graph columns, the round-0 opened flags, the active records' stream offsets -- under a BLAKE2b trailer, to a
// temporary name, fsynced and renamed. A resume refuses a bad trailer, another L / input / build, or a file shorter
// than recorded; otherwise it truncates every file to its recorded length and continues at the recorded step.
// GR-4 (GR4_PREREG.md §3): two steps for the injection barrier (ST_INJ at Phase S's entry, ST_LINJ at Phase P's) and
// the injections' identities in the header (PLCKPT06), checked by the caller before any file is truncated.
// GR-7 (GR7_PREREG.md §2b, c; PLCKPT07): the header carries a BLAKE2b-128 of each segment (graphs.seg, opened.seg,
// records.seg, barriers.jsonl) over its recorded prefix -- hashed incrementally, the bytes appended since the last
// checkpoint read back at each one -- and of the residue pass's PL_NZPREV table; a resume re-hashes every prefix and
// refuses a mismatch (or another table) after the other checks and before any file is truncated.
// GR-8a (GR8A_PREREG.md §2; PLCKPT08): graphs.seg holds 24-byte rows (h1, h2, status, dropped, born int16, the record
// slot uint32 or none); the records go to recs.seg in arrival order (a dropped map graph keeps none); five prefixes are
// hashed (graphs.seg, recs.seg, opened.seg, records.seg, barriers.jsonl); valued is int16 in ckpt.bin. PLCKPT07 refused.
// GR-8b (GR8B_PREREG.md §6; PLCKPT09): the test hook --sweep-sample=<k> is in the header (the run identity); a resume
// with another k (or none) is refused; PLCKPT08 refused. The export reads recs.seg's recorded prefix digest.
#pragma once
#include "plsteps.h"
#include "blake2b.h"
#include <fcntl.h>

#ifndef PL_SOURCE_ID
#define PL_SOURCE_ID "unknown"
#endif

#define CKPT_MAGIC "PLCKPT09"
#define CKPT_VERSION 1
#define GSEG_ROW 24
#define NSEG 5

enum { ST_D0 = 0, ST_R0, ST_SWEEP, ST_DEND, ST_INJ, ST_DET, ST_LINJ, ST_PS, ST_AUDIT, ST_OUTPUT, ST_DONE };

struct Step {                                   // where the run continues
    int32_t step = ST_D0, s = 1, r = 1, pr = 1;
    char pre[16] = {0};
};

struct CkptHead {
    char magic[8];
    uint32_t version;
    int32_t L;
    uint8_t fp[16];                             // BLAKE2b-128 of prev.rec | prev.val | L
    char build[64];
    Step at;
    int32_t barrier;
    int64_t opened, last_new_nz, last_new_unknown;
    uint64_t cnt[NERR];
    int32_t collide;
    int64_t n_graphs, n_keys, rec_bytes, n_records, log_bytes, n_active, t_n, n_recs;
    double elapsed;
    int32_t inj_flags;                          // INJ_EARLY | INJ_EARLY_DONE | INJ_LATE_DONE (inject.h)
    uint8_t inj_early[32], inj_late[32];        // the files' BLAKE2b-256
    uint8_t seg_b2[NSEG][16];                   // GR-8a: graphs.seg, recs.seg, opened.seg, records.seg, barriers.jsonl
    uint8_t nzfp[16];                           // GR-7: the PL_NZPREV table's BLAKE2b-128
    int64_t sweep_sample;                       // GR-8b: --sweep-sample's k (0: none)
    int64_t audit_failed;                       // GR-8b: the audit's count (a checkpoint follows the audit)
};

inline std::string hex(const uint8_t *p, int n)
{
    static const char *d = "0123456789abcdef";
    std::string s;
    for (int i = 0; i < n; i++) { s += d[p[i] >> 4]; s += d[p[i] & 15]; }
    return s;
}

static const char *const SEG_NAME[NSEG] = {"graphs.seg", "recs.seg", "opened.seg", "records.seg", "barriers.jsonl"};

inline void input_fingerprint(const Prev &P, int L, uint8_t *fp)
{
    res::Blake2b h(16);
    h.update(P.rec.data(), P.rec.size());
    h.update((const uint8_t *)P.val.data(), P.val.size() * 4);
    int32_t l = L;
    h.update((const uint8_t *)&l, 4);
    h.final(fp);
}

inline void fsync_path(const std::string &p)
{
    int fd = open(p.c_str(), O_RDONLY);
    if (fd >= 0) { fsync(fd); close(fd); }
}

inline long file_size(const std::string &p)
{
    struct stat st;
    return stat(p.c_str(), &st) ? -1 : (long)st.st_size;
}

// the state a checkpoint covers
// GR-8h (GR8H_PREREG.md): the outputs' progress, as read from ckpt/outputs.prog
struct OutProg {
    uint8_t ckpt_tr[16] = {0}, stream_b2[16] = {0};
    int64_t stream_len = 0, stream_nrec = 0, e_done = 0, so = 0, rb_bytes = 0, points = 0;
    res::Blake2b sh = res::Blake2b(16), rb = res::Blake2b(32);
    std::vector<int64_t> offs;
};
struct RunState {
    int L = 0;
    std::string dir;                            // <out>/ckpt
    HGraphs *G = nullptr; HKeys *O = nullptr; HR0 *T = nullptr; Active *A = nullptr; Stream *SR = nullptr;
    FILE *log = nullptr; std::string log_path;
    const Prev *P = nullptr;
    int32_t inj_flags = 0;
    uint8_t inj_early[32] = {0}, inj_late[32] = {0};
    res::Blake2b seg[NSEG] = {res::Blake2b(16), res::Blake2b(16), res::Blake2b(16), res::Blake2b(16), res::Blake2b(16)};
    long seg_done[NSEG] = {0, 0, 0, 0, 0};      // the bytes of each segment already hashed
    uint8_t nzfp[16] = {0};
    long sweep_sample = 0;                      // GR-8b: the test hook, part of the run identity
    long audit_failed = 0;                      // GR-8b: carried by the checkpoint after the audit
    uint8_t ckpt_tr[16] = {0};                  // GR-8h: the last checkpoint's trailer (the progress file binds it)
    bool have_prog = false;                     // GR-8h: a resume inside the outputs, from ckpt/outputs.prog
    OutProg prog;
    std::string seg_path(int i) const { return i == NSEG - 1 ? log_path : dir + "/" + SEG_NAME[i]; }
};

// ---------------------------------------------------------------- GR-8h: the outputs' progress (GR8H_PREREG.md §1-2)
// ckpt/outputs.prog, PLOUTP01: the binding to the checkpoint (ckpt.bin's trailer; the stream's recorded length, record
// count and digest), the progress (records done, the stream offset read, records.bin's bytes), the BLAKE2b states of the
// stream's prefix [0, offset) and of records.bin's prefix, records.idx's offsets so far; a BLAKE2b-128 trailer
static_assert(std::is_trivially_copyable<res::Blake2b>::value, "the BLAKE2b states are saved as their bytes");
static_assert(sizeof(res::Blake2b) == 224, "PLOUTP01's layout is the BLAKE2b struct's (the GR-8h review)");
inline std::string outprog_path(const RunState &S) { return S.dir + "/outputs.prog"; }
inline void outprog_write(const RunState &S, const OutProg &P)
{
    std::vector<uint8_t> b(8);
    memcpy(b.data(), "PLOUTP01", 8);
    auto put = [&](const void *p, size_t n) { const uint8_t *q = (const uint8_t *)p; b.insert(b.end(), q, q + n); };
    put(P.ckpt_tr, 16); put(P.stream_b2, 16);
    put(&P.stream_len, 8); put(&P.stream_nrec, 8); put(&P.e_done, 8); put(&P.so, 8); put(&P.rb_bytes, 8); put(&P.points, 8);
    put(&P.sh, sizeof P.sh); put(&P.rb, sizeof P.rb);
    int64_t n = P.offs.size(); put(&n, 8); if (n) put(P.offs.data(), (size_t)n * 8);
    uint8_t tr[16];
    res::blake2b(b.data(), b.size(), tr, 16);
    put(tr, 16);
    std::string tmp = outprog_path(S) + ".tmp";
    FILE *f = open_or_die(tmp, "wb");
    if (fwrite(b.data(), 1, b.size(), f) != b.size() || fflush(f) || fsync(fileno(f))) { perror(tmp.c_str()); exit(3); }
    fclose(f);
    if (rename(tmp.c_str(), outprog_path(S).c_str())) { perror("rename outputs.prog"); exit(3); }
    fsync_path(S.dir);
}
// read and check the progress file against this checkpoint; false if absent; a refusal if present and wrong
inline bool outprog_read(const RunState &S, const uint8_t *ckpt_tr, long stream_len, long stream_nrec, const uint8_t *stream_b2,
                         OutProg &P)
{
    if (file_size(outprog_path(S)) < 0) return false;
    std::vector<uint8_t> b = slurp(outprog_path(S));
    size_t need = 8 + 32 + 6 * 8 + sizeof P.sh + sizeof P.rb + 8;
    auto bad = [&](const char *why) { fprintf(stderr, "refusal: %s: %s\n", outprog_path(S).c_str(), why); exit(3); };
    if (b.size() < need + 16 || memcmp(b.data(), "PLOUTP01", 8)) bad("not a PLOUTP01 file");
    uint8_t tr[16];
    res::blake2b(b.data(), b.size() - 16, tr, 16);
    if (memcmp(tr, &b[b.size() - 16], 16)) bad("fails its integrity check");
    size_t q = 8;
    auto get = [&](void *p, size_t n) { if (q + n > b.size() - 16) bad("truncated"); memcpy(p, &b[q], n); q += n; };
    get(P.ckpt_tr, 16); get(P.stream_b2, 16);
    get(&P.stream_len, 8); get(&P.stream_nrec, 8); get(&P.e_done, 8); get(&P.so, 8); get(&P.rb_bytes, 8); get(&P.points, 8);
    get(&P.sh, sizeof P.sh); get(&P.rb, sizeof P.rb);
    int64_t n; get(&n, 8);
    if (n < 0 || (uint64_t)n > (b.size() - 16 - q) / 8 || q + (size_t)n * 8 != b.size() - 16) bad("its offsets do not fill it");
    P.offs.resize(n); if (n) get(P.offs.data(), (size_t)n * 8);
    if (memcmp(P.ckpt_tr, ckpt_tr, 16)) bad("it belongs to another checkpoint (ckpt.bin's trailer differs)");
    if (P.stream_len != stream_len || P.stream_nrec != stream_nrec || memcmp(P.stream_b2, stream_b2, 16))
        bad("it binds another record stream than the checkpoint's");
    if (P.so < 0 || P.so > stream_len || P.e_done < 0 || P.e_done > stream_nrec || P.rb_bytes < 0) bad("its progress is out of range");
    // (the GR-8h review, finding 2: the restored states and the progress are consistent before anything uses them --
    // every record is 36 + 12 nt bytes in the stream and 16 + 12 nt in records.bin)
    if (P.sh.c > 128 || P.sh.outlen != 16 || P.rb.c > 128 || P.rb.outlen != 32) bad("its BLAKE2b states are malformed");
    if (P.so != P.rb_bytes + 20 * P.e_done) bad("its stream offset, records.bin bytes and records done disagree");
    return true;
}

// hash a segment's bytes [S.seg_done[i], upto) into its running state, read back from the file
inline void seg_advance(RunState &S, int i, long upto)
{
    if (upto == S.seg_done[i]) return;
    FILE *f = open_or_die(S.seg_path(i), "rb");
    if (fseek(f, S.seg_done[i], SEEK_SET)) { fprintf(stderr, "refusal: %s cannot be read back\n", S.seg_path(i).c_str()); exit(3); }
    std::vector<uint8_t> buf((size_t)1 << 24);
    for (long left = upto - S.seg_done[i]; left > 0;) {
        size_t k = (size_t)std::min<long>(left, (long)buf.size());
        if (fread(buf.data(), 1, k, f) != k) { fprintf(stderr, "refusal: %s is shorter than %ld bytes\n", S.seg_path(i).c_str(), upto); exit(3); }
        S.seg[i].update(buf.data(), k);
        left -= k;
    }
    fclose(f);
    S.seg_done[i] = upto;
}

// the BLAKE2b-128 of a file (the PL_NZPREV table); an absent file hashes as empty
inline void file_b2(const std::string &p, uint8_t *out)
{
    res::Blake2b h(16);
    if (FILE *f = fopen(p.c_str(), "rb")) {
        std::vector<uint8_t> buf((size_t)1 << 24);
        size_t k;
        while ((k = fread(buf.data(), 1, buf.size(), f)) > 0) h.update(buf.data(), k);
        fclose(f);
    }
    h.final(out);
}

struct CkptWriter {                             // a hashing writer
    FILE *f; res::Blake2b h{16}; size_t n = 0;
    void put(const void *p, size_t k)
    {
        if (k && fwrite(p, 1, k, f) != k) { perror("checkpoint"); exit(3); }
        h.update((const uint8_t *)p, k);
        n += k;
    }
};

inline void ckpt_write(RunState &S, const Step &at, int barrier, long opened, long lnz, long lun, device_vector<ull> &cnt,
                       device_vector<int> &collide, double elapsed)
{
    double t0 = pl_now();
    HGraphs &G = *S.G;
    // 1. the segments
    {
        FILE *f = open_or_die(S.dir + "/graphs.seg", "ab");
        const long BLK = 1 << 20;
        std::vector<uint8_t> buf((size_t)BLK * GSEG_ROW);
        for (long g0 = G.nseg; g0 < G.n; g0 += BLK) {
            long m = std::min(BLK, G.n - g0);
            hfor(m, [&](long i) {
                long g = g0 + i; uint8_t *row = &buf[(size_t)i * GSEG_ROW];
                memcpy(&row[0], &G.h1[g], 8); memcpy(&row[8], &G.h2[g], 8); row[16] = G.stat[g]; row[17] = G.dropped[g];
                memcpy(&row[18], &G.born[g], 2); memcpy(&row[20], &G.ridx[g], 4); });
            if (fwrite(buf.data(), GSEG_ROW, m, f) != (size_t)m) { perror("graphs.seg"); exit(3); }
        }
        fflush(f); fsync(fileno(f)); fclose(f);
        FILE *r = open_or_die(S.dir + "/recs.seg", "ab");
        long nr = G.nrec - G.nrseg;
        if (nr && fwrite(&G.rec[(size_t)(G.nrseg - G.nmap) * REC], REC, nr, r) != (size_t)nr) { perror("recs.seg"); exit(3); }
        fflush(r); fsync(fileno(r)); fclose(r);
        if (!S.O->seg) { fprintf(stderr, "refusal: opened.seg is not open for the opened keys\n"); exit(3); }
        S.O->sync();                                // GR-8d: the keys were appended as they were added
        S.SR->sync();
        fflush(S.log); fsync(fileno(S.log));
    }
    // 2. ckpt.bin, under its trailer, to a temporary name
    CkptHead h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, CKPT_MAGIC, 8); h.version = CKPT_VERSION; h.L = S.L;
    input_fingerprint(*S.P, S.L, h.fp);
    snprintf(h.build, sizeof h.build, "%s", PL_SOURCE_ID);
    h.at = at; h.barrier = barrier; h.opened = opened; h.last_new_nz = lnz; h.last_new_unknown = lun;
    std::vector<ull> hc = to_host(cnt); for (int k = 0; k < NERR; k++) h.cnt[k] = hc[k];
    h.collide = to_host(collide)[0];
    h.n_graphs = G.n; h.n_keys = S.O->n(); h.rec_bytes = S.SR->bytes; h.n_records = S.SR->nrec; h.log_bytes = ftell(S.log);
    h.n_active = S.A->n(); h.t_n = S.T->n; h.elapsed = elapsed; h.n_recs = G.nrec;
    h.inj_flags = S.inj_flags; memcpy(h.inj_early, S.inj_early, 32); memcpy(h.inj_late, S.inj_late, 32);
    {   // GR-7: the segments' prefixes, hashed incrementally
        long len[NSEG] = {G.n * (long)GSEG_ROW, G.nrec * (long)REC, S.O->n() * 16, S.SR->bytes, (long)h.log_bytes};
        for (int i = 0; i < NSEG; i++) {
            seg_advance(S, i, len[i]);
            res::Blake2b c = S.seg[i];
            c.final(h.seg_b2[i]);
        }
        memcpy(h.nzfp, S.nzfp, 16);
    }
    h.sweep_sample = S.sweep_sample; h.audit_failed = S.audit_failed;
    std::string tmp = S.dir + "/ckpt.bin.tmp";
    CkptWriter w; w.f = open_or_die(tmp, "wb");
    w.put(&h, sizeof h);
    w.put(G.known.data(), G.n);
    w.put(G.val.data(), (size_t)G.n * 4);
    if (ctl().kill_point == "ckpt" && ctl().kill_barrier == barrier - 1) {   // halfway through ckpt.bin.tmp
        fflush(w.f);
        printf("KILL in the checkpoint after barrier %d\n", barrier - 1);
        fflush(stdout); fflush(stderr);
        raise(SIGKILL);
    }
    w.put(G.valued.data(), (size_t)G.n * 2);
    w.put(G.dispatched.data(), G.n);
    w.put((const uint8_t *)S.T->obits.data(), (S.T->n + 7) / 8);   // GR-8d2: the bitset is the bytes (little-endian)
    w.put(S.A->pos.data(), (size_t)S.A->n() * 8);
    uint8_t tr[16]; w.h.final(tr);
    if (fwrite(tr, 1, 16, w.f) != 16) { perror("checkpoint"); exit(3); }
    memcpy(S.ckpt_tr, tr, 16);                      // GR-8h
    fflush(w.f); fsync(fileno(w.f)); fclose(w.f);
    if (rename(tmp.c_str(), (S.dir + "/ckpt.bin").c_str())) { perror("rename"); exit(3); }
    fsync_path(S.dir);
    // GR-8h (the review's finding 1): a new checkpoint supersedes any outputs' progress file (none is written after the
    // outputs begin, so this file is only ever an earlier run's)
    if (unlink(outprog_path(S).c_str()) && errno != ENOENT) { perror(outprog_path(S).c_str()); exit(3); }
    G.nseg = G.n; G.nrseg = G.nrec;
    G.map_prefix(S.dir + "/recs.seg");          // GR-8d2: the records from now on served from recs.seg
    clog().cur["ckpt"].calls++;
    printf("  checkpoint: barrier %d, %ld graphs, %ld keys, %ld records, %ld active | %.2f s\n", barrier - 1, G.n, S.O->n(),
           S.SR->nrec, S.A->n(), pl_now() - t0);
}

// GR-8i (GR8I_PREREG.md §3): a resume accepts a checkpoint written by another build only through --resume-build=<sha>,
// naming exactly the checkpoint's build, and only a build in this list. Between the listed build and this one native/
// differs only in the elimination (plsteps.h), plelim, this flag and the tests; PLCKPT09 is unchanged.
static const char *const PL_RESUME_COMPAT[] = {"75af4b1c081f992660626f1b3228150b721abd50"};
inline std::string &resume_build() { static std::string s; return s; }

// read and check ckpt.bin; `accept` refuses what the caller cannot resume (GR-4: the injections) before any file is
// truncated; truncate the files; rebuild the state. Returns the header (the step, the counters).
template <class Accept>
inline CkptHead ckpt_resume(RunState &S, device_vector<ull> &cnt, device_vector<int> &collide, Accept accept)
{
    std::vector<uint8_t> b = slurp(S.dir + "/ckpt.bin");
    if (b.size() < sizeof(CkptHead) + 16) { fprintf(stderr, "refusal: ckpt.bin too short\n"); exit(3); }
    uint8_t tr[16];
    res::blake2b(b.data(), b.size() - 16, tr, 16);
    if (memcmp(tr, &b[b.size() - 16], 16)) { fprintf(stderr, "refusal: ckpt.bin fails its integrity check\n"); exit(3); }
    CkptHead h;
    memcpy(&h, b.data(), sizeof h);
    if (memcmp(h.magic, CKPT_MAGIC, 8) || h.version != CKPT_VERSION) { fprintf(stderr, "refusal: ckpt.bin has another format\n"); exit(3); }
    if (h.L != S.L) { fprintf(stderr, "refusal: ckpt.bin is for L = %d\n", h.L); exit(3); }
    uint8_t fp[16];
    input_fingerprint(*S.P, S.L, fp);
    if (memcmp(fp, h.fp, 16)) { fprintf(stderr, "refusal: ckpt.bin was written for other inputs\n"); exit(3); }
    if (strncmp(h.build, PL_SOURCE_ID, sizeof h.build)) {
        std::string hb(h.build, strnlen(h.build, sizeof h.build)), rb = resume_build();
        bool listed = false;
        for (const char *c : PL_RESUME_COMPAT) listed |= hb == c;
        if (rb.empty()) { fprintf(stderr, "refusal: ckpt.bin was written by build %s, this is %s\n", hb.c_str(), PL_SOURCE_ID); exit(3); }
        if (rb != hb) {
            fprintf(stderr, "refusal: ckpt.bin was written by build %s; --resume-build=%s names another build\n", hb.c_str(), rb.c_str());
            exit(3);
        }
        if (!listed) {
            fprintf(stderr, "refusal: ckpt.bin was written by build %s, which is not in this build's resume list (GR8I_PREREG.md §3)\n", hb.c_str());
            exit(3);
        }
        printf("RESUME ACROSS BUILDS: ckpt.bin was written by build %s, this is %s (--resume-build, GR8I_PREREG.md §3)\n",
               hb.c_str(), PL_SOURCE_ID);
    }
    long n = h.n_graphs, nrec = h.n_recs;
    size_t need = sizeof h + (size_t)n * 8 + (h.t_n + 7) / 8 + (size_t)h.n_active * 8 + 16;
    if (b.size() != need) { fprintf(stderr, "refusal: ckpt.bin has %zu bytes, its header implies %zu\n", b.size(), need); exit(3); }
    accept(h);
    if (memcmp(h.nzfp, S.nzfp, 16)) { fprintf(stderr, "refusal: ckpt.bin was written with another residue table (PL_NZPREV)\n"); exit(3); }
    if (h.sweep_sample != S.sweep_sample) {
        fprintf(stderr, "refusal: the run was started with --sweep-sample=%ld, this resume has %ld (the run identity)\n",
                (long)h.sweep_sample, S.sweep_sample);
        exit(3);
    }
    long len[NSEG] = {n * (long)GSEG_ROW, nrec * (long)REC, (long)h.n_keys * 16, (long)h.rec_bytes, (long)h.log_bytes};
    memcpy(S.ckpt_tr, &b[b.size() - 16], 16);       // GR-8h: this checkpoint's trailer
    // GR-8h: inside the outputs, a progress file carries the stream's prefix state; the stream's consumed prefix is holes
    bool prog = outprog_read(S, S.ckpt_tr, (long)h.rec_bytes, (long)h.n_records, h.seg_b2[3], S.prog);
    if (prog && h.at.step != ST_OUTPUT) { fprintf(stderr, "refusal: %s exists, but the checkpoint is not at the outputs\n", outprog_path(S).c_str()); exit(3); }
    if (prog && h.n_active) { fprintf(stderr, "refusal: %s exists, but the checkpoint holds %ld active records (the stream's prefix is punched)\n", outprog_path(S).c_str(), (long)h.n_active); exit(3); }
    if (prog) {                                     // GR-8h: records.bin's prefix against the saved state, before any change
        std::string rp = S.dir.substr(0, S.dir.rfind('/')) + "/records.bin";
        if (file_size(rp) < S.prog.rb_bytes) { fprintf(stderr, "refusal: %s is shorter than the progress file's %ld bytes\n", rp.c_str(), (long)S.prog.rb_bytes); exit(3); }
        res::Blake2b chk(32);
        FILE *r = open_or_die(rp, "rb");
        std::vector<uint8_t> buf((size_t)1 << 24);
        for (int64_t left = S.prog.rb_bytes; left > 0;) {
            size_t k = (size_t)std::min<int64_t>(left, (int64_t)buf.size());
            if (fread(buf.data(), 1, k, r) != k) { fprintf(stderr, "refusal: %s unreadable\n", rp.c_str()); exit(3); }
            chk.update(buf.data(), k);
            left -= k;
        }
        fclose(r);
        uint8_t d1[32], d2[32];
        res::Blake2b c2 = S.prog.rb;
        chk.final(d1); c2.final(d2);
        if (memcmp(d1, d2, 32)) { fprintf(stderr, "refusal: %s: its first %ld bytes differ from the progress file's\n", rp.c_str(), (long)S.prog.rb_bytes); exit(3); }
    }
    S.have_prog = prog;
    {   // GR-7 / GR-8a: every segment's recorded prefix, re-hashed from the file, before anything is truncated
        for (int i = 0; i < NSEG; i++) {
            long s = file_size(S.seg_path(i));
            if (s < len[i]) { fprintf(stderr, "refusal: %s has %ld bytes, the checkpoint recorded %ld\n", S.seg_path(i).c_str(), s, len[i]); exit(3); }
            S.seg[i] = res::Blake2b(16); S.seg_done[i] = 0;
            if (i == 3 && prog) { S.seg[i] = S.prog.sh; S.seg_done[i] = (long)S.prog.so; }   // GR-8h: the suffix only
            seg_advance(S, i, len[i]);
            res::Blake2b c = S.seg[i];
            uint8_t d[16];
            c.final(d);
            if (memcmp(d, h.seg_b2[i], 16)) {
                fprintf(stderr, "refusal: %s: its first %ld bytes differ from the checkpoint's (BLAKE2b-128 %s, recorded %s)\n",
                        S.seg_path(i).c_str(), len[i], hex(d, 16).c_str(), hex(h.seg_b2[i], 16).c_str());
                exit(3);
            }
        }
    }
    S.inj_flags = h.inj_flags; memcpy(S.inj_early, h.inj_early, 32); memcpy(S.inj_late, h.inj_late, 32);
#ifndef PL_MUTANT_NO_TRUNCATE
    for (int i = 0; i < NSEG; i++) if (truncate(S.seg_path(i).c_str(), len[i])) { perror(S.seg_path(i).c_str()); exit(3); }
#else
    for (int i = 0; i < NSEG; i++) if (i != 3 && truncate(S.seg_path(i).c_str(), len[i])) { perror(S.seg_path(i).c_str()); exit(3); }
#endif
    // the graphs
    HGraphs &G = *S.G;
    G = HGraphs();
    G.resize(n);
    {
        FILE *f = open_or_die(S.seg_path(0), "rb");
        const long BLK = 1 << 20;
        std::vector<uint8_t> buf((size_t)BLK * GSEG_ROW);
        for (long g0 = 0; g0 < n; g0 += BLK) {
            long m = std::min(BLK, n - g0);
            if (fread(buf.data(), GSEG_ROW, m, f) != (size_t)m) { fprintf(stderr, "refusal: graphs.seg unreadable\n"); exit(3); }
            hfor(m, [&](long i) {
                long g = g0 + i; const uint8_t *row = &buf[(size_t)i * GSEG_ROW];
                memcpy(&G.h1[g], &row[0], 8); memcpy(&G.h2[g], &row[8], 8); G.stat[g] = row[16]; G.dropped[g] = row[17];
                memcpy(&G.born[g], &row[18], 2); memcpy(&G.ridx[g], &row[20], 4); });
        }
        fclose(f);
        G.nrec = nrec;
        if (file_size(S.seg_path(1)) < nrec * (long)REC) { fprintf(stderr, "refusal: recs.seg unreadable\n"); exit(3); }
        G.map_prefix(S.seg_path(1));                // GR-8d2: the checkpointed records mapped, not read
        // every record slot named once, every name a slot
        std::vector<uint8_t> used((nrec + 7) / 8, 0);
        long named = 0;
        for (long g = 0; g < n; g++) {
            uint32_t x = G.ridx[g];
            if (x == HGraphs::NOREC) { if (!G.dropped[g]) { fprintf(stderr, "refusal: graphs.seg: graph %ld is not dropped and has no record\n", g); exit(3); } continue; }
            if ((long)x >= nrec || (used[x >> 3] >> (x & 7) & 1)) { fprintf(stderr, "refusal: graphs.seg: graph %ld names record %u twice or past %ld\n", g, x, nrec); exit(3); }
            used[x >> 3] |= 1 << (x & 7); named++;
        }
        if (named != nrec) { fprintf(stderr, "refusal: recs.seg holds %ld records, graphs.seg names %ld\n", nrec, named); exit(3); }
    }
    size_t q = sizeof h;
    memcpy(G.known.data(), &b[q], n); q += n;
    memcpy(G.val.data(), &b[q], (size_t)n * 4); q += (size_t)n * 4;
    memcpy(G.valued.data(), &b[q], (size_t)n * 2); q += (size_t)n * 2;
    memcpy(G.dispatched.data(), &b[q], n); q += n;
    G.order.resize(n);
    for (long g = 0; g < n; g++) G.order[g] = g;
    psort(G.order, [&](long x, long y) { return G.h1[x] != G.h1[y] ? G.h1[x] < G.h1[y] : (G.h2[x] != G.h2[y] ? G.h2[x] < G.h2[y] : x < y); });
    G.nseg = n; G.nrseg = nrec;
    // the round-0 opened flags
    if (h.t_n != S.T->n) { fprintf(stderr, "refusal: the round-0 table has %ld entries, the checkpoint %ld\n", S.T->n, (long)h.t_n); exit(3); }
    std::fill(S.T->obits.begin(), S.T->obits.end(), 0);
    memcpy(S.T->obits.data(), &b[q], (h.t_n + 7) / 8);
    q += (h.t_n + 7) / 8;
    // the opened keys, read in place and sorted (GR-8a: one temporary copy, no batch copies)
    {
        *S.O = HKeys();
        S.O->k.resize(h.n_keys);
        FILE *f = open_or_die(S.seg_path(2), "rb");
        if (h.n_keys && fread(S.O->k.data(), sizeof(H128), h.n_keys, f) != (size_t)h.n_keys) { fprintf(stderr, "refusal: opened.seg unreadable\n"); exit(3); }
        fclose(f);
        psort(S.O->k, [](const H128 &x, const H128 &y) { return x < y; });
        for (long i = 1; i < (long)h.n_keys; i++) if (S.O->k[i] == S.O->k[i - 1]) { fprintf(stderr, "refusal: opened.seg holds a key twice\n"); exit(3); }
    }
    // the stream and the active set
    {
        FILE *f = open_or_die(S.seg_path(3), "rb");
        *S.A = Active();
        for (long i = 0; i < h.n_active; i++) { int64_t p; memcpy(&p, &b[q + 8 * i], 8); active_load(*S.A, f, p); }
        fclose(f);
#ifndef PL_MUTANT_NO_TRUNCATE
        S.SR->open_at(S.seg_path(3), h.rec_bytes, h.n_records, true);
#else
        S.SR->open_at(S.seg_path(3), file_size(S.seg_path(3)), h.n_records, false);   // the mutant: append after the leftovers
#endif
    }
    std::vector<ull> hc(NERR); for (int k = 0; k < NERR; k++) hc[k] = h.cnt[k];
    cnt = device_vector<ull>(hc.begin(), hc.end());
    collide.assign(1, h.collide);
    printf("resumed: barrier %d next, step %d, %ld graphs (%ld records), %ld keys, %ld records (%ld active)\n", h.barrier, h.at.step, n,
           nrec, (long)h.n_keys, (long)h.n_records, (long)h.n_active);
    return h;
}

// GR-8b: the BLAKE2b-128 of segment i's prefix [0, upto) -- the bytes a checkpoint has hashed (refused otherwise)
inline std::string seg_digest(const RunState &S, int i, long upto)
{
    if (S.seg_done[i] != upto) {
        fprintf(stderr, "refusal: %s: %ld bytes hashed, the export needs %ld (export right after a checkpoint)\n",
                S.seg_path(i).c_str(), S.seg_done[i], upto);
        exit(3);
    }
    res::Blake2b c = S.seg[i];
    uint8_t d[16];
    c.final(d);
    return hex(d, 16);
}
