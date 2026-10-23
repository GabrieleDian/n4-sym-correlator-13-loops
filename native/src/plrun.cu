// gpu_rewrite GR-5 (GR5_PREREG.md): the --presat P(L) to its fixpoint on one node (GR3_REFERENCE.md: the owner-resident
// `--presat --presat-audit --budget=0 --post-s-sweep` semantics) -- d0 -> r0 -> Phase D sweeps -> Phase S
// (determination, budget 0, the elimination on a zero-triple round) -> Phase P (frontier, test, determination) -> the
// audit -- with the state in host tables, every growing pass in chunks under --chunk-budget, and a checkpoint after
// every step that changes the state (--resume continues from it). GR-3's outputs, byte for byte.
//
//   plrun <g3dir> <L> <outdir> [--chunk-budget=<size>] [--device-cap=<size>] [--test-passes=<P>] [--resume]
//         [--no-checkpoint] [--stop-after=<barrier>|D|S|P] [--kill-at=<barrier>:<open|stream|ckpt>]
//         [--export] [--inject-values=<file>] [--late-inject=<file>]
// GR-4 (GR4_PREREG.md): --stop-after=D / S / P stop after Phase D, after Phase S (at Phase P's entry) or after Phase P,
// with a checkpoint and the state export <outdir>/export/<D|S|P>/ (nz.bin, unknown.bin, export.json); --export writes
// export/final/ after the outputs. --inject-values=<file> runs the injection barrier at Phase S's entry (the file is in
// the run identity); --late-inject=<file>, on a resume only, at Phase P's entry (l13_memory LI). inject.h has the file.
// <g3dir>: prev.rec / prev.val (the nonzero loop-(L-1) graphs), cur.rec / cur.idx (validation: dataset indices).
// GR-7 (GR7_PREREG.md §2): a `cur.nonzero` marker says the dataset holds the nonzero graphs only (L = 12's NZ file): a
// discovered graph outside it gets a distinct negative index -1 - k (k-th in hash order), and one whose value is not 0
// counts in graphs_not_in_dataset (a failure; the outputs stay well-formed for its inspection). The PL_NZPREV table's BLAKE2b-128 is in the checkpoint, the export, the summary.
// Writes <outdir>/: barriers.jsonl (one line per barrier), summary.json, emit.bin (per discovered graph: dataset
// index int64, status u8, dropped u8, known u8, pad, value int32, born int32, valued int32), records.bin (per record:
// nterms int32, rhsV int64, rden int32, then nterms x (dataset index int64, a int32)), chunks.jsonl (chunk counts,
// host bytes, device peak; not part of any sha), ckpt/ (graphs.seg, opened.seg, records.seg, ckpt.bin).
// GR-8b (GR8B_PREREG.md §1, 2, 6): a `cur.none` marker = no loop-L dataset (every graph at -1 - k, k its rank in hash
// order; no cur.* or loop_<L>.idx read); records.idx (the offset of every 2^18-th record of records.bin); the export
// PLEXP02 references recs.seg slots and is bound (export.json: the counts, recs.seg's prefix digest, emit.bin's and
// records.bin's BLAKE2b-256; summary.json: those and export/final/export.json's); a checkpoint after the audit (the
// export's records on disk; a resume redoes only the outputs); --sweep-sample=<k> (a test hook in the run identity:
// each Phase D sweep takes the k undispatched nonzero graphs with the smallest hashes).
// GR-8d (GR8D_PREREG.md §1-2): a memory line per stage of a barrier in chunks.jsonl; the opened keys appended to
// opened.seg as they are added; the open's slots as 12-byte rows, spilled to <ckpt>/open.spill past --open-spill bytes
// (default 2 GiB; 0 spills every barrier); a barrier with more than --solve-stream terms (default 2^28; 0: every
// barrier) leaves its records in the stream and solves them a block (--solve-block bytes, default the chunk budget)
// at a time; a request set past --req-spill rows (default 2^26) spills to <ckpt>/req.*.spill. Outputs unchanged.
// GR-8d2 (GR8D2_PREREG.md §1-3, 5): the checkpointed records served from a read-only mapping of <ckpt>/recs.seg (the
// tail since the last checkpoint in memory); the round-0 table at 22 B an entry and a bitset, its (u, w1, w2) in
// <ckpt>/r0side.bin, mapped; chunks.jsonl's lines carry the memory by kind (RssAnon + RssShmem, sampled every 20 ms
// for its maximum; RssFile); an earlier process's spill files removed at the start. Outputs unchanged.
// GR-8f (GR8F_PREREG.md): the run lock <outdir>/ckpt/plrun.lock (O_EXCL; a refusal names its holder; released on every
// controlled exit; a killed process leaves it -- remove it by hand once the holder is known to be dead).
// GR-8g (GR8G_PREREG.md): --stop-file=<path>, SIGUSR1 or SIGTERM ask for a stop at the next checkpoint (STOPPED, exit
// 0); --drop-stream deletes ckpt/records.seg after the outputs; every barrier line carries the node's per-NUMA-node
// memory, compaction / THP / major-fault deltas and the process's major faults and bytes read.
// GR-8h (GR8H_PREREG.md): --consume-stream [--consume-block=<size>, default 4 GiB] punches the record stream block by
// block as records.bin is written, behind ckpt/outputs.prog; a resume inside the outputs continues from it.
#include "inject.h"
#include <climits>
#include <atomic>
#include <thread>
#include <chrono>
#include <dirent.h>
#include <sys/stat.h>
#include <cerrno>
#include <ctime>
#include <array>

// ---------------------------------------------------------------- D0: the rung parents of an embedded graph
// For p < q and r < s among the common solid neighbours of p and q: decrement (p, q) and (r, s), add z = n joined to
// p, r, q, s (scripts/rung_parents.py). Planarity on the derived embedding: G' = G minus the solid diagonals removed;
// z goes into a face of G' holding all four (each once); z's rotation is their face order, the orientation checked by
// Euler. No such face: non-planar if G' is 3-connected (skipped), else undecided (counted, residue).
#define RP_OK 1
#define RP_NONPLANAR 0
#define RP_UNDEC -1
#define RP_ERR -2
#define RIDX_EVERY (1L << 18)                    // GR-8b: records.idx's stride
HD inline int rung_parent(const FG &G, int p, int q, int r, int s, FG &F)
{
    const int n = G.n;
    if (n + 1 > MAXN) return RP_ERR;
    int8_t net[MAXN][MAXN];
    for (int x = 0; x < n; x++) for (int y = 0; y < n; y++) net[x][y] = 0;
    for (int x = 0; x < n; x++) for (int i = G.off[x]; i < G.off[x + 1]; i++) net[x][G.nbr[i]] += 1;
    for (int k = 0; k < G.nd; k++) { net[G.du[k]][G.dv[k]] -= 1; net[G.dv[k]][G.du[k]] -= 1; }
    net[p][q] -= 1; net[q][p] -= 1; net[r][s] -= 1; net[s][r] -= 1;
    // G' = G without the solid pairs whose net dropped to 0
    FG H;
    H.n = n; H.nd = 0;
    int o = 0;
    for (int x = 0; x < n; x++) {
        H.off[x] = o;
        for (int i = G.off[x]; i < G.off[x + 1]; i++) { int y = G.nbr[i]; if (net[x][y] == 1) H.nbr[o++] = y; }
        H.deg[x] = o - H.off[x];
    }
    H.off[n] = o; H.ne = o;
    for (int x = 0; x < n; x++)
        for (int i = H.off[x]; i < H.off[x + 1]; i++) { int w = H.nbr[i], j = H.off[w]; while (j < H.off[w + 1] && H.nbr[j] != x) j++; H.inv[i] = j; }
    // a face of G' holding p, r, q, s, each once: the corner (incoming tail) of each
    uint8_t seen[MAXE];
    for (int d = 0; d < H.ne; d++) seen[d] = 0;
    const int want[4] = {p, r, q, s};
    for (int d0 = 0; d0 < H.ne; d0++) {
        if (seen[d0]) continue;
        int ord[4], tail[4], cnt[4] = {0, 0, 0, 0}, k = 0, e = d0, guard = 0;
        do {
            seen[e] = 1;
            int x = H.nbr[e], t = H.nbr[H.inv[e]];
            for (int w = 0; w < 4; w++) if (x == want[w]) { cnt[w]++; if (k < 4) { ord[k] = w; tail[k] = t; } k++; }
            e = face_next(H, e);
            if (++guard > MAXE) return RP_ERR;
        } while (e != d0);
        if (k != 4 || !cnt[0] || !cnt[1] || !cnt[2] || !cnt[3]) continue;
        // z joins the face: dart x -> z after the tail t in x's rotation; z's rotation in face order (or reversed)
        for (int orient = 0; orient < 2; orient++) {
            F.n = n + 1;
            int z = n, oo = 0;
            for (int x = 0; x < n; x++) {
                F.off[x] = oo;
                int wi = -1; for (int w = 0; w < 4; w++) if (want[ord[w]] == x) wi = w;
                for (int i = H.off[x]; i < H.off[x + 1]; i++) {
                    if (oo >= MAXE) return RP_ERR;
                    F.nbr[oo++] = H.nbr[i];
                    if (wi >= 0 && H.nbr[i] == tail[wi]) { if (oo >= MAXE) return RP_ERR; F.nbr[oo++] = z; }
                }
                F.deg[x] = oo - F.off[x];
            }
            F.off[z] = oo;
            for (int w = 0; w < 4; w++) { if (oo >= MAXE) return RP_ERR; F.nbr[oo++] = want[ord[orient ? 3 - w : w]]; }
            F.deg[z] = 4; F.off[n + 1] = oo; F.ne = oo;
            F.nd = 0;
            for (int x = 0; x < n; x++) for (int y = x + 1; y < n; y++)
                for (int m = net[x][y]; m < 0; m++) { if (F.nd >= MAXD) return RP_ERR; F.du[F.nd] = x; F.dv[F.nd] = y; F.nd++; }
            int bad = 0;
            for (int x = 0; x <= n && !bad; x++)
                for (int i = F.off[x]; i < F.off[x + 1]; i++) {
                    int w = F.nbr[i], j = F.off[w];
                    while (j < F.off[w + 1] && F.nbr[j] != x) j++;
                    if (j == F.off[w + 1]) { bad = 1; break; }
                    F.inv[i] = j;
                }
            if (!bad && euler_ok(F)) return RP_OK;
        }
        return RP_ERR;
    }
    return kappa3_any(H) == 1 ? RP_NONPLANAR : RP_UNDEC;
}

HD inline int rung_parents(const FG &G, int mode, uint8_t *out, int cap, int *undec)
{
    uint32_t adj[MAXN];
    for (int v = 0; v < G.n; v++) adj[v] = adjmask(G, v);
    int k = 0;
    for (int p = 0; p < G.n; p++)
        for (int q = p + 1; q < G.n; q++) {
            uint32_t com = adj[p] & adj[q];
            for (int r = 0; r < G.n; r++) {
                if (!((com >> r) & 1u)) continue;
                for (int s = r + 1; s < G.n; s++) {
                    if (!((com >> s) & 1u)) continue;
                    FG F;
                    int res = rung_parent(G, p, q, r, s, F);
                    if (res == RP_UNDEC) { (*undec)++; continue; }
                    if (res == RP_ERR) { (*undec) += 1000; continue; }
                    if (res != RP_OK) continue;
                    if (mode == 1 && k < cap) rec_from_fg(F, out + (long)k * REC, 0);
                    k++;
                }
            }
        }
    return k;
}

// ---------------------------------------------------------------- the node's counters (monitoring)
// GR-8g (GR8G_PREREG.md §4): per NUMA node AnonPages / FilePages / MemFree (the node is exclusive), /proc/vmstat's
// compaction / THP / major-fault counters, the process's own major faults and bytes read
struct SysNow {
    std::vector<std::array<long, 3>> numa;       // kB: AnonPages, FilePages, MemFree
    long pgmajfault = 0, compact_stall = 0, thp_alloc = 0, thp_fallback = 0, majflt = 0, read_bytes = 0;
};
inline SysNow sys_now()
{
    SysNow x;
    for (int n = 0;; n++) {
        char path[96];
        snprintf(path, sizeof path, "/sys/devices/system/node/node%d/meminfo", n);
        FILE *f = fopen(path, "r");
        if (!f) break;
        std::array<long, 3> v = {0, 0, 0};
        char line[256];
        int k;
        while (fgets(line, sizeof line, f)) {
            long a;
            if (sscanf(line, "Node %d AnonPages: %ld", &k, &a) == 2) v[0] = a;
            else if (sscanf(line, "Node %d FilePages: %ld", &k, &a) == 2) v[1] = a;
            else if (sscanf(line, "Node %d MemFree: %ld", &k, &a) == 2) v[2] = a;
        }
        fclose(f);
        x.numa.push_back(v);
    }
    if (FILE *f = fopen("/proc/vmstat", "r")) {
        char name[128]; long a;
        while (fscanf(f, "%127s %ld", name, &a) == 2) {
            if (!strcmp(name, "pgmajfault")) x.pgmajfault = a;
            else if (!strcmp(name, "compact_stall")) x.compact_stall = a;
            else if (!strcmp(name, "thp_fault_alloc")) x.thp_alloc = a;
            else if (!strcmp(name, "thp_fault_fallback")) x.thp_fallback = a;
        }
        fclose(f);
    }
    if (FILE *f = fopen("/proc/self/stat", "r")) {   // field 12: majflt (after the command's closing parenthesis)
        char buf[1024];
        size_t n = fread(buf, 1, sizeof buf - 1, f);
        buf[n] = 0;
        fclose(f);
        if (char *p = strrchr(buf, ')')) {
            long v[10] = {0};
            char st;
            if (sscanf(p + 2, "%c %ld %ld %ld %ld %ld %ld %ld %ld %ld", &st, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8]) >= 9)
                x.majflt = v[8];
        }
    }
    if (FILE *f = fopen("/proc/self/io", "r")) {
        char line[128];
        while (fgets(line, sizeof line, f)) sscanf(line, "read_bytes: %ld", &x.read_bytes);
        fclose(f);
    }
    return x;
}

// ---------------------------------------------------------------- the memory by kind
// GR-8d2 (GR8D2_PREREG.md §3): VmRSS counts the mapped files' pages (RssFile: clean, reclaimable under pressure); the
// OOM-relevant memory is RssAnon + RssShmem, for which /proc keeps no high-water mark: a thread samples it every 20 ms
// (a spike shorter than that is missed -- touching a GiB takes longer)
struct MemNow { long rss = 0, hwm = 0, anon = 0, file = 0, shmem = 0; };
inline MemNow mem_now()
{
    MemNow m;
    if (FILE *f = fopen("/proc/self/status", "r")) {
        char line[256];
        while (fgets(line, sizeof line, f)) {
            sscanf(line, "VmRSS: %ld", &m.rss); sscanf(line, "VmHWM: %ld", &m.hwm); sscanf(line, "RssAnon: %ld", &m.anon);
            sscanf(line, "RssFile: %ld", &m.file); sscanf(line, "RssShmem: %ld", &m.shmem);
        }
        fclose(f);
    }
    return m;
}
struct AnonSampler {
    std::atomic<long> hwm{0};
    std::atomic<bool> stop{false};
    std::thread th;
    void start()
    {
        th = std::thread([this] {
            while (!stop) {
                MemNow m = mem_now();
                long a = m.anon + m.shmem, h = hwm.load();
                while (a > h && !hwm.compare_exchange_weak(h, a)) {}
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        });
    }
    long take(long now) { return std::max(hwm.exchange(now), now); }   // the interval's maximum; the next starts at now
    ~AnonSampler() { stop = true; if (th.joinable()) th.join(); }
};

// ---------------------------------------------------------------- the run
enum { DET_CONT = 0, DET_ELIM, DET_EMPTY };

struct Run {
    int L = 0, hmode = HASH_MURMUR3, barrier = 0, passes = 1;
    std::string out, gdir;
    Prev P; Table LT; HR0 T; HGraphs G; HKeys O; Active A; Stream SR;
    device_vector<ull> cnt; device_vector<int> collide;
    FILE *log = nullptr, *clf = nullptr;
    long opened = 0, last_new_nz = 0, last_new_unknown = 0, zero_outside = 0;
    bool nzonly = false;                          // GR-7: the dataset (cur.*) holds the nonzero graphs only
    bool nodataset = false;                       // GR-8b: cur.none -- no loop-L dataset
    long sweep_sample = 0;                        // GR-8b: --sweep-sample's k (0: none)
    std::string emit_b2, records_b2, ridx_b2, export_final_b2;   // GR-8b: the outputs' BLAKE2b-256
    size_t emit_bytes = 0, records_bytes = 0, ridx_bytes = 0;
    int d0_passes = 1;                            // GR-8a: d0's parent-hash passes (0: auto)
    long consume_block = 0;                       // GR-8h: --consume-stream's block (0: off)
    size_t test_budget = 0;                       // GR-8a: --test-budget (auto passes)
    double t0 = 0, elapsed0 = 0;
    RunState RS;

    double wall() { return pl_now() - t0 + elapsed0; }
    int t_passes = 0; size_t t_store = 0; double t_est = 0;   // GR-8a: the last test's passes, store, estimate (chunk log)
    void note_test(const TestOut &t) { t_passes = t.passes; t_store = std::max(t_store, t.peak_bytes); t_est = t.est_bytes; }
    long n_registered() { long c = 0; for (long g = 0; g < G.n; g++) c += !G.dropped[g]; return c; }
    std::vector<long> select(int what)            // 0 nz.run \ dispatched, 1 unknown.run, 2 nz.run
    {
        std::vector<long> ids;
        for (long g = 0; g < G.n; g++) {
            if (G.dropped[g]) continue;
            bool nz = G.known[g] && G.val[g] != 0, unk = G.stat[g] == 0 && !G.known[g];
            if ((what == 0 && nz && !G.dispatched[g]) || (what == 1 && unk) || (what == 2 && nz)) ids.push_back(g);
        }
        return ids;
    }
    void dispatch(const std::vector<long> &ids) { for (long g : ids) G.dispatched[g] = 1; }

    // the chunk log: one line per barrier or stage (not part of any sha)
    void chunk_line(const char *tag)
    {
        MemNow m = mem_now();
        long rss = m.rss, hwm = m.hwm, anon = m.anon + m.shmem, ahwm = sampler.take(anon);
        hwm = std::max(hwm, stage_max_hwm);            // GR-8d: the barrier's high-water mark over its stages
        stage_max_hwm = 0;
        peak_kb = std::max(peak_kb, hwm);
        ahwm = std::max(ahwm, stage_max_ahwm);         // GR-8d2: the same for the anonymous memory
        stage_max_ahwm = 0;
        anon_peak_kb = std::max(anon_peak_kb, ahwm);
        fprintf(clf, "{\"barrier\": %d, \"tag\": \"%s\", \"passes\": {", barrier, tag);
        bool first = true;
        for (auto &kv : clog().cur) {
            fprintf(clf, "%s\"%s\": {\"calls\": %ld, \"chunks\": %ld, \"items\": %ld, \"max_items\": %ld, \"splits\": %ld, "
                         "\"max_call_chunks\": %ld}", first ? "" : ", ", kv.first.c_str(), kv.second.calls, kv.second.chunks,
                    kv.second.items, kv.second.max_items, kv.second.splits, kv.second.max_call_chunks);
            first = false;
        }
        // GR-8a: the host tables by component; the interval's own peak (VmHWM, reset after every line) and its starting
        // RSS; the run's peak; the last test's passes, largest pass store and auto estimate
        // GR-8d2: "graphs" is the keys and the records in memory (the tail), "graphs_recs" every record, "recs_mem" the
        // tail, "recs_mapped" the mapped prefix; "r0" the table in memory, "r0_side" its mapped side file; the memory by
        // kind at the line (anon_kb = RssAnon + RssShmem, file_kb = RssFile) and the anonymous interval / run maxima
        fprintf(clf, "}, \"host_bytes\": {\"graphs\": %zu, \"graphs_keys\": %zu, \"graphs_recs\": %zu, \"recs_mem\": %zu, "
                     "\"recs_mapped\": %zu, \"opened\": %zu, \"r0\": %zu, \"r0_side\": %zu, "
                     "\"active\": %zu, \"prev\": %zu}, \"n_graphs\": %ld, \"n_recs\": %ld, \"n_recs_mem\": %ld, \"n_opened\": %ld, \"n_active\": %ld, "
                     "\"dev_peak\": %zu, \"rss_start_kb\": %ld, \"rss_kb\": %ld, \"hwm_kb\": %ld, \"peak_kb\": %ld, "
                     "\"anon_start_kb\": %ld, \"anon_kb\": %ld, \"file_kb\": %ld, \"anon_hwm_kb\": %ld, \"anon_peak_kb\": %ld, "
                     "\"test\": {\"passes\": %d, \"store_bytes\": %zu, \"est_bytes\": %.0f}, %s\"wall\": %.2f}\n",
                G.bytes(), (size_t)G.n * 40, (size_t)G.nrec * REC, (size_t)(G.nrec - G.nmap) * REC, G.mapped_bytes(), O.bytes(),
                T.bytes(), T.side_bytes(), A.bytes(), P.rec.size() + P.val.size() * 4,
                G.n, G.nrec, G.nrec - G.nmap, O.n(), A.n(), clog().dev_peak, rss_start_kb, rss, hwm, peak_kb,
                anon_start_kb, anon, m.file, ahwm, anon_peak_kb, t_passes, t_store, t_est, sys_fields().c_str(), wall());
        fflush(clf);
        clog().cur.clear();
        t_passes = 0; t_store = 0; t_est = 0;
        if (FILE *c = fopen("/proc/self/clear_refs", "w")) { fputs("5", c); fclose(c); }   // reset VmHWM
        rss_start_kb = rss; stage_rss = rss;
        anon_start_kb = anon; stage_anon = anon;
    }
    long rss_start_kb = 0, peak_kb = 0;
    // GR-8g: the node's counters on every barrier line, as deltas since the previous one (numa: the node's state)
    SysNow sys_prev;
    std::string sys_fields()
    {
        SysNow x = sys_now();
        std::string o = "\"numa\": [";
        for (size_t n = 0; n < x.numa.size(); n++)
            o += (n ? ", [" : "[") + std::to_string(x.numa[n][0]) + ", " + std::to_string(x.numa[n][1]) + ", " + std::to_string(x.numa[n][2]) + "]";
        o += "], \"vm\": {\"pgmajfault\": " + std::to_string(x.pgmajfault - sys_prev.pgmajfault) +
             ", \"compact_stall\": " + std::to_string(x.compact_stall - sys_prev.compact_stall) +
             ", \"thp_fault_alloc\": " + std::to_string(x.thp_alloc - sys_prev.thp_alloc) +
             ", \"thp_fault_fallback\": " + std::to_string(x.thp_fallback - sys_prev.thp_fallback) +
             "}, \"majflt\": " + std::to_string(x.majflt - sys_prev.majflt) +
             ", \"read_bytes\": " + std::to_string(x.read_bytes - sys_prev.read_bytes) + ", ";
        sys_prev = x;
        return o;
    }
    AnonSampler sampler;                          // GR-8d2
    long anon_start_kb = 0, anon_peak_kb = 0, stage_anon = 0, stage_max_ahwm = 0;
    // GR-8d (GR8D_PREREG.md §1): one line per stage of a barrier (test, open, register, records, keys, solve, ckpt): its
    // own VmHWM (reset after the line), its starting RSS and the barrier's store counts. No "tag" and no "hwm_kb" key,
    // so earlier judges' readers skip it; the barrier's own line takes the maximum over its stages.
    long stage_rss = 0, stage_max_hwm = 0;
    void stage(const char *name, const std::string &counts)
    {
        MemNow m = mem_now();
        long rss = m.rss, hwm = m.hwm, anon = m.anon + m.shmem, ahwm = sampler.take(anon);
        peak_kb = std::max(peak_kb, hwm);
        stage_max_hwm = std::max(stage_max_hwm, hwm);
        anon_peak_kb = std::max(anon_peak_kb, ahwm);
        stage_max_ahwm = std::max(stage_max_ahwm, ahwm);
        int b = strcmp(name, "ckpt") ? barrier : barrier - 1;   // (a checkpoint follows its barrier)
        fprintf(clf, "{\"barrier\": %d, \"stage\": \"%s\", \"rss_start_kb\": %ld, \"rss_kb\": %ld, \"stage_hwm_kb\": %ld, "
                     "\"anon_start_kb\": %ld, \"anon_kb\": %ld, \"file_kb\": %ld, \"stage_anon_hwm_kb\": %ld, "
                     "\"counts\": {%s}, \"wall\": %.2f}\n", b, name, stage_rss, rss, hwm, stage_anon, anon, m.file, ahwm,
                counts.c_str(), wall());
        fflush(clf);
        if (FILE *c = fopen("/proc/self/clear_refs", "w")) { fputs("5", c); fclose(c); }
        stage_rss = rss; stage_anon = anon;
    }
    std::string test_counts(const TestOut &t)
    {
        char c[256];
        snprintf(c, sizeof c, "\"passes\": %d, \"store_bytes\": %zu, \"failed\": %ld, \"rows\": %ld, \"keys\": %ld", t.passes, t.peak_bytes,
                 t.failed, t.rows, t.keys);
        return c;
    }

    // one barrier: open the requests, solve, log. `pub_nz`: graphs made nonzero before the barrier by an injection
    // (GR-7: production's new_nz counts them at the injection barrier)
    void barrier_open(const char *tag, Requests &Q, const std::string &extra, long pub_nz = 0)
    {
        ctl().barrier = barrier;
        OpenStats os = open_requests(Q, L, hmode, LT, G, P, T, &SR, &A, barrier, cnt, collide);
        mark_opened(Q, O, T);
        opened += Q.n;
        { char c[96]; snprintf(c, sizeof c, "\"keys\": %ld, \"opened\": %ld", Q.n, O.n()); stage("keys", c); }
        SolveStats ss = os.stream_p0 >= 0 ? solve_streamed(A, G, barrier, SR, os.stream_p0, os.stream_records)
                                          : solve_active(A, G, barrier);       // GR-8d: a large barrier solves streamed
        { char c[96]; snprintf(c, sizeof c, "\"active_records\": %ld, \"active_terms\": %zu", A.n(), A.gid.size()); stage("solve", c); }
        long nreg = n_registered(), nnz = select(2).size(), nunk = select(1).size();
        long new_nz = os.new_inherit_nz + ss.new_nz + pub_nz;
        fprintf(log, "{\"barrier\": %d, \"tag\": \"%s\", \"records\": %ld, \"candidates\": %ld, \"slots\": %ld, \"new_graphs\": %ld, "
                     "\"new_dropped\": %ld, \"new_inherit_nz\": %ld, \"new_unknown\": %ld, \"valued\": %ld, \"new_nz\": %ld, "
                     "\"n_opened\": %ld, \"n_registered\": %ld, \"n_nonzero\": %ld, \"n_unknown\": %ld, \"n_blocked\": %ld, "
                     "\"residue_fibres\": %ld, \"unbalanced\": %ld, \"conflicts\": %ld, \"guards\": %ld, \"wall\": %.2f%s}\n",
                barrier, tag, os.records, os.candidates, os.slots, os.new_graphs, os.new_dropped, os.new_inherit_nz,
                os.new_unknown, ss.valued, new_nz, opened, nreg, nnz, nunk, ss.blocked, os.residue, ss.unbalanced,
                ss.conflicts, ss.guards, wall(), extra.c_str());
        fflush(log);
        printf("[%3d] %-6s records %9ld | new: graphs %8ld (dropped %8ld, I %7ld, U %7ld), valued %7ld, new_nz %7ld | opened %9ld, "
               "registered %8ld, nonzero %8ld, unknown %7ld, blocked %7ld | %.1f s\n", barrier, tag, os.records, os.new_graphs,
               os.new_dropped, os.new_inherit_nz, os.new_unknown, ss.valued, new_nz, opened, nreg, nnz, nunk, ss.blocked, wall());
        fflush(stdout);
        if (ss.unbalanced || ss.conflicts || os.residue) { fprintf(stderr, "refusal: unbalanced %ld, conflicts %ld, residue %ld\n",
                                                                   ss.unbalanced, ss.conflicts, os.residue); exit(3); }
        last_new_nz = new_nz; last_new_unknown = os.new_unknown;
        chunk_line(tag);
        barrier++;
    }

    // a sweep-shaped barrier (Phase D, Phase P): survey the drivers, test, open the failing keys
    long sweep(const char *tag, const std::vector<long> &drivers, bool *zero_work)
    {
        TestOut t;
        if (!drivers.empty()) t = survey_test(G, drivers, O, T, false, false, L, hmode, passes, cnt, "survey", test_budget);
        note_test(t);
        stage("test", test_counts(t));
        if (t.collisions || t.guard) { fprintf(stderr, "refusal: survey collisions %ld, guard %ld\n", t.collisions, t.guard); exit(3); }
        *zero_work = t.failed == 0;
        char ex[256];
        snprintf(ex, sizeof ex, ", \"drivers\": %zu, \"contributions\": %ld, \"keys\": %ld, \"failed\": %ld, \"balanced\": %ld",
                 drivers.size(), t.rows, t.keys, t.failed, t.balanced);
        if (*zero_work && std::string(tag).rfind("p", 0) == 0) {   // Phase P's zero-work close: no barrier
            fprintf(log, "{\"barrier\": %d, \"tag\": \"%s-close\"%s}\n", barrier, tag, ex); fflush(log);
            printf("[   ] %-6s zero-work close: drivers %zu, contributions %ld, keys %ld\n", tag, drivers.size(), t.rows, t.keys);
            dispatch(drivers);
            return 0;
        }
        barrier_open(tag, t.req, ex);
        dispatch(drivers);
        return t.failed;
    }

    // one determination round at budget 0; the elimination and the drain barrier on a zero-triple round
    int det_round(const char *pre, int r)
    {
        std::vector<long> und = select(1);
        if (und.empty()) return DET_EMPTY;
        TestOut t = survey_test(G, und, O, T, false, true, L, hmode, passes, cnt, "survey", test_budget);
        note_test(t);
        stage("test", test_counts(t));
        if (t.collisions) { fprintf(stderr, "refusal: det survey collisions %ld\n", t.collisions); exit(3); }
        if (t.failed == 0) {
            ElimOut eo = eliminate(A, G, barrier);         // GR-8i: by components (plsteps.h)
            if (!eo.refusal.empty()) { fprintf(stderr, "%s\n", eo.refusal.c_str()); exit(3); }
            const ElimStats &es = eo.st;
            printf("  elimination: %ld unknowns in %ld components, %ld parameters; full rank %ld (%ld unknowns), none "
                   "determined %ld (%ld), today's route %ld (%ld) | %.1f s\n", eo.unknowns, eo.comps, eo.params, eo.route[0],
                   eo.route_unk[0], eo.route[1], eo.route_unk[1], eo.route[2], eo.route_unk[2], eo.wall);
            {
                char c[512];
                snprintf(c, sizeof c, "\"rows\": %ld, \"unknowns\": %ld, \"components\": %ld, \"parameters\": %ld, "
                         "\"route_c\": [%ld, %ld], \"route_c1\": [%ld, %ld], \"route_d\": [%ld, %ld], \"published\": %ld, \"elim_s\": %.2f",
                         es.rows, eo.unknowns, eo.comps, eo.params, eo.route[0], eo.route_unk[0], eo.route[1], eo.route_unk[1],
                         eo.route[2], eo.route_unk[2], es.published, eo.wall);
                stage("elim", c);
            }
            fprintf(log,"{\"barrier\": %d, \"tag\": \"%selim\", \"undetermined\": %zu, \"rows\": %ld, \"pivots\": %ld, "
                         "\"published\": %ld, \"empty\": %ld, \"inconsistent\": %ld}\n", barrier, pre, und.size(), es.rows,
                    es.pivots, es.published, es.empty, es.inconsistent);
            printf("[%3d] %selim undetermined %zu: rows %ld, pivots %ld, published %ld, inconsistent %ld\n", barrier, pre,
                   und.size(), es.rows, es.pivots, es.published, es.inconsistent);
            if (es.inconsistent) { fprintf(stderr, "refusal: an inconsistent row\n"); exit(3); }
            Requests Q0;                                  // the drain barrier: a solve with no new record
            std::string tag = std::string(pre) + "drain";
            barrier_open(tag.c_str(), Q0, ", \"drain\": 1");
            return DET_ELIM;
        }
        char ex[128];
        snprintf(ex, sizeof ex, ", \"undetermined\": %zu, \"triples\": %ld, \"det_round\": %d", und.size(), t.rows, r);
        std::string tag = std::string(pre) + "det" + std::to_string(r);
        barrier_open(tag.c_str(), t.req, ex);
        return DET_CONT;
    }

    void d0();
    void r0()
    {
        std::vector<long> drivers = select(0);
        TestOut t = survey_test(G, drivers, O, T, true, false, L, hmode, passes, cnt, "survey", test_budget);
        note_test(t);
        stage("test", test_counts(t));
        if (t.collisions || t.guard) { fprintf(stderr, "refusal: r0 collisions %ld, guard %ld\n", t.collisions, t.guard); exit(3); }
        char ex[256];
        snprintf(ex, sizeof ex, ", \"drivers\": %zu, \"contributions\": %ld, \"items\": %ld, \"keys\": %ld, \"failed\": %ld, "
                                "\"pulled\": %ld, \"via_row\": %ld, \"balanced\": %ld", drivers.size(), t.rows, t.items, t.keys,
                 t.failed, t.failed_item, t.failed - t.failed_item, t.balanced);
        barrier_open("r0", t.req, ex);
        dispatch(drivers);
    }
    long audit()
    {
        std::vector<long> all = select(2);
        TestOut t = survey_test(G, all, O, T, true, false, L, hmode, passes, cnt, "survey", test_budget);
        note_test(t);
        stage("test", test_counts(t));
        long failed = t.failed + t.collisions + t.guard;
        fprintf(log, "{\"tag\": \"audit\", \"drivers\": %zu, \"contributions\": %ld, \"items\": %ld, \"keys\": %ld, \"failed\": %ld}\n",
                all.size(), t.rows, t.items, t.keys, t.failed);
        fflush(log);
        printf("audit: drivers %zu, contributions %ld, r0 items %ld, keys offered %ld, failed %ld\n", all.size(), t.rows, t.items, t.keys, t.failed);
        chunk_line("audit");
        return failed;
    }
    long outputs(std::vector<int64_t> &gidx);
    void inject(const InjFile &F, bool late);
    void export_state(const std::string &kind);
};

// ---------------------------------------------------------------- d0, chunked (GR-3's semantics and order)
struct RCand { uint64_t h1, h2; int32_t img; long x; };

// the rung parents of images [a, b) on the device: count, (split if over budget), fill, canonicalise.
// Returns false if over budget (b - a > 1); else appends (hash, image, global index) and returns the records if asked.
// GR-8a: count_only stops after the count (the chunk plan); PP > 1 keeps only the candidates of hash range qq
static bool rung_chunk(const Prev &P, long a, long b, int L, int hmode, long xbase, std::vector<RCand> &out,
                       device_vector<ull> &cnt, device_vector<int> &collide, long *nr_out,
                       const std::vector<long> *want = nullptr, std::vector<uint8_t> *want_rec = nullptr,
                       bool count_only = false, int PP = 1, int qq = 0)
{
    long n = b - a;
    device_vector<uint8_t> drec(P.rec.begin() + (size_t)a * REC, P.rec.begin() + (size_t)b * REC);
    device_vector<int> rc(n), und(n, 0);
    const uint8_t *pr = RAW(drec); int *c = RAW(rc), *ud = RAW(und);
    thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(n), [=] HD (long i) {
        FG g; fg_from_rec(pr + i * REC, g); int u = 0; c[i] = rung_parents(g, 0, 0, 0, &u); ud[i] = u; });
    long nundec = thrust::reduce(und.begin(), und.end(), 0L);
    if (nundec) { fprintf(stderr, "refusal: %ld rung parents undecided or in error (residue)\n", nundec); exit(3); }
    device_vector<long> off(n + 1, 0);
    thrust::inclusive_scan(rc.begin(), rc.end(), off.begin() + 1);
    long NR = off[n];
    *nr_out = NR;
    if (!want && n > 1 && (size_t)NR * 640 > clog().budget) return false;
    if (count_only) return true;
    device_vector<uint8_t> prec((size_t)NR * REC);
    device_vector<int> pimg(NR, -1);
    { const long *of = RAW(off); uint8_t *o = RAW(prec); int *pi = RAW(pimg); int Lm = L; ull *ec = RAW(cnt); long ia = a;
      thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(n), [=] HD (long i) {
          FG g; fg_from_rec(pr + i * REC, g); int u = 0; long s = of[i], cap = of[i + 1] - s;
          int k = rung_parents(g, 1, o + s * REC, (int)cap, &u);
#ifdef PL_MUTANT_FILL_RUNG
          k = k > 0 ? k - 1 : k;
#endif
          if (k != cap) bump(ec, E_SURVEY_FILL);              // the fill must reproduce the count (GR-3 review 1)
          for (int t = 0; t < k && t < cap; t++) { pi[s + t] = (int)(ia + i); o[(s + t) * REC + 2] = (uint8_t)Lm; } }); }
    refuse_on_fill(cnt, "the rung parents");                  // before any candidate is read
    if (want) {                                               // the records of the wanted candidates (local indices)
        device_vector<long> w(want->begin(), want->end());
        device_vector<uint8_t> g((size_t)want->size() * REC);
        const long *wp = RAW(w); const uint8_t *s = RAW(prec); uint8_t *d = RAW(g);
        thrust::for_each(counting_iterator<long>(0), counting_iterator<long>((long)want->size()), [=] HD (long j) {
            for (int t = 0; t < REC; t++) d[j * REC + t] = s[wp[j] * REC + t]; });
        *want_rec = to_host(g);
        return true;
    }
    Canonical cp;
    canon_records(prec, NR, hmode, false, cp, cnt, E_PREV_REC, E_PREV_AUT);
    dev_sample();
    // in-chunk F7: equal hashes compare codes; a different code under one hash refuses (GR-3)
    {
        device_vector<long> perm(NR);
        lexsort(perm, {&cp.h1, &cp.h2});
        device_vector<int> col(1, 0);
        const long *p = RAW(perm); const uint64_t *x = RAW(cp.h1), *y = RAW(cp.h2); const uint8_t *cd = RAW(cp.code); int *cc = RAW(col);
        thrust::for_each(counting_iterator<long>(1), counting_iterator<long>(NR), [=] HD (long i) {
            long u = p[i], v = p[i - 1];
            if (x[u] != x[v] || y[u] != y[v]) return;
            for (int t = 0; t < CODE; t++) if (cd[u * CODE + t] != cd[v * CODE + t]) { aadd32(cc, 1); return; } });
        if ((int)col[0]) { fprintf(stderr, "refusal: hash collisions among the rung parents\n"); exit(3); }
    }
    std::vector<uint64_t> h1 = to_host(cp.h1), h2 = to_host(cp.h2); std::vector<int> pi = to_host(pimg);
    if (PP <= 1) {
        size_t o = out.size();
        out.resize(o + NR);
        hfor(NR, [&](long i) { out[o + i] = {h1[i], h2[i], pi[i], xbase + i}; });
    } else
        for (long i = 0; i < NR; i++) if (hpass(h1[i], PP) == qq) out.push_back({h1[i], h2[i], pi[i], xbase + i});
    return true;
}

void Run::d0()
{
    // GR-8a (GR8A_PREREG.md §5): d0 in parent-hash passes, with GR-3's semantics and order. A counting pass fixes the
    // image chunks and every candidate's global index; pass q regenerates the candidates of every image and keeps the
    // parents of its hash range: their records, their survey, the triples, the dry open of the candidate entries not
    // counted yet (one byte per round-0 entry), and the choice per (image, parent) pair. The passes are increasing hash
    // ranges, so the chosen entries come in GR-3's (parent hash, image) order.
    std::vector<std::pair<long, long>> chunks;     // image ranges, in order
    std::vector<long> img_x0(P.n + 1, 0);          // the first global candidate index of each image chunk start
    long xb = 0;
    clog().call("d0_count");
    for (long a = 0; a < P.n;) {
        long b = std::min(P.n, a + chunk_items(REC + 32L * 640));
        long nr = 0;
        std::vector<RCand> none;
        while (!rung_chunk(P, a, b, L, hmode, xb, none, cnt, collide, &nr, nullptr, nullptr, true)) { clog().split("d0_count"); b = a + std::max(1L, (b - a) / 2); }
        clog().chunk("d0_count", b - a);
        chunks.push_back({a, b});
        img_x0[a] = xb;
        xb += nr;
        a = b;
    }
    refuse_on_fill(cnt, "the rung parents");
    long NRT = xb;
    int PD = d0_passes;
    if (PD <= 0) PD = (int)std::max(1L, (long)std::ceil(1.25 * (double)NRT * 190.0 / (double)test_budget));
    printf("d0: %ld rung parents (image-local candidates), %d pass%s\n", NRT, PD, PD > 1 ? "es" : "");
    std::vector<uint8_t> nmc(T.n, 0);              // a round-0 entry's fibre: 0 not counted, 1 {one member}, 2 otherwise
    std::vector<uint8_t> seen((T.n + 7) / 8, 0);   // the candidate entries met (their number is d0_candidate_entries)
    std::vector<long> chosen;
    long NPAR = 0, NPAIRS = 0;
    for (int q = 0; q < PD; q++) {
        std::vector<RCand> rc;
        clog().call("d0_rung");
        for (auto &ch : chunks) {
            long nr = 0;
            if (!rung_chunk(P, ch.first, ch.second, L, hmode, img_x0[ch.first], rc, cnt, collide, &nr, nullptr, nullptr, false, PD, q)) {
                fprintf(stderr, "refusal: a d0 chunk over its budget on a later pass\n"); exit(3);
            }
            clog().chunk("d0_rung", ch.second - ch.first);
        }
        refuse_on_fill(cnt, "the rung parents");
        long NR = rc.size();
        psort(rc, [](const RCand &p, const RCand &q2) {
            if (p.h1 != q2.h1) return p.h1 < q2.h1;
            if (p.h2 != q2.h2) return p.h2 < q2.h2;
            return p.img != q2.img ? p.img < q2.img : p.x < q2.x; });
        std::vector<long> par_rep;                 // the first candidate (sorted position) of each distinct parent
        std::vector<std::pair<int, int>> pairs;    // (image, parent), in sorted order
        for (long t = 0; t < NR; t++) {
            bool newpar = t == 0 || rc[t].h1 != rc[t - 1].h1 || rc[t].h2 != rc[t - 1].h2;
            if (newpar) par_rep.push_back(t);
            if (newpar || rc[t].img != rc[t - 1].img) pairs.push_back({rc[t].img, (int)par_rep.size() - 1});
        }
        long NP = par_rep.size();
        // the parents' records: the representative candidates regenerated chunk by chunk
        std::vector<uint8_t> prec((size_t)NP * REC);
        {
            std::vector<std::pair<long, long>> need(NP);          // (global x, parent)
            for (long j = 0; j < NP; j++) need[j] = {rc[par_rep[j]].x, j};
            std::sort(need.begin(), need.end());
            size_t w = 0;
            for (size_t c = 0; c < chunks.size(); c++) {
                auto &ch = chunks[c];
                long x0 = img_x0[ch.first], x1 = c + 1 < chunks.size() ? img_x0[chunks[c + 1].first] : xb;
                std::vector<long> want; std::vector<long> who;
                while (w < need.size() && need[w].first < x1) { want.push_back(need[w].first - x0); who.push_back(need[w].second); w++; }
                if (want.empty()) continue;
                std::vector<RCand> dummy; std::vector<uint8_t> wr; long nr = 0;
                rung_chunk(P, ch.first, ch.second, L, hmode, x0, dummy, cnt, collide, &nr, &want, &wr);
                for (size_t i = 0; i < who.size(); i++) memcpy(&prec[(size_t)who[i] * REC], &wr[i * REC], REC);
            }
            refuse_on_fill(cnt, "the rung parents (records)");
        }
        rc = std::vector<RCand>();
        // the parents' survey: candidate round-0 keys per (image, parent)
        std::vector<std::pair<int, int>> pairset(pairs);
        std::sort(pairset.begin(), pairset.end());
        struct Tri { int32_t img, par; long e; };
        std::vector<Tri> tri;
        clog().call("d0_survey");
        for (long a = 0; a < NP;) {
            long b = std::min(NP, a + chunk_items(DRIVER_BYTES + 40 * ROW_BYTES));
            for (;;) {
                long nd = b - a;
                device_vector<uint8_t> drec(prec.begin() + (size_t)a * REC, prec.begin() + (size_t)b * REC);
                Canonical dc;
                canon_records(drec, nd, hmode, true, dc, cnt, E_PREV_REC, E_PREV_AUT);
                long room = (long)(clog().budget / ROW_BYTES) - nd * DRIVER_BYTES / ROW_BYTES;
                long maxrows = nd > 1 ? std::max(1L, room) : -1;
                Survey S;
                survey(drec, dc, L, hmode, S, cnt, false, maxrows);
                if (maxrows >= 0 && S.np > maxrows) { clog().split("d0_survey"); b = a + std::max(1L, nd / 2); continue; }
                dev_sample();
                std::vector<uint8_t> cl = to_host(S.cls); std::vector<uint64_t> k1 = to_host(S.h1), k2 = to_host(S.h2);
                std::vector<int> dv = to_host(S.drv);
                std::vector<long> e(S.np);
                hfor(S.np, [&](long p) { e[p] = pc_keyable(cl[p]) ? T.find(k1[p], k2[p]) : -1; });
                for (long p = 0; p < S.np; p++) {
                    if (e[p] < 0) continue;
                    std::pair<int, int> key(T.gi[e[p]], (int)(a + dv[p]));
                    if (std::binary_search(pairset.begin(), pairset.end(), key)) tri.push_back({key.first, key.second, e[p]});
                }
                break;
            }
            clog().chunk("d0_survey", b - a);
            a = b;
        }
        prec = std::vector<uint8_t>();
        pairset = std::vector<std::pair<int, int>>();
        std::sort(tri.begin(), tri.end(), [](const Tri &x, const Tri &y) {
            if (x.img != y.img) return x.img < y.img;
            if (x.par != y.par) return x.par < y.par;
            return x.e < y.e; });
        tri.erase(std::unique(tri.begin(), tri.end(), [](const Tri &x, const Tri &y) { return x.img == y.img && x.par == y.par && x.e == y.e; }), tri.end());
        // the candidate entries not counted yet: a dry open (each fibre's distinct members), cached
        {
            std::vector<long> ents;
            for (auto &t : tri) { seen[t.e >> 3] |= 1 << (t.e & 7); if (!nmc[t.e]) ents.push_back(t.e); }
            std::sort(ents.begin(), ents.end()); ents.erase(std::unique(ents.begin(), ents.end()), ents.end());
            std::vector<int> nm;
            Requests Qd;
            for (long e : ents) Qd.push(T.h1[e], T.h2[e], T.cV(e), T.sigma[e], 1, 0, -1, e, nullptr);
            open_requests(Qd, L, hmode, LT, G, P, T, &SR, &A, barrier, cnt, collide, &nm, "d0_dry_open");
            for (size_t i = 0; i < ents.size(); i++) nmc[ents[i]] = nm[i] == 1 ? 1 : 2;
        }
        long missing = 0;
        for (auto &pr : pairs) {
            Tri lo{pr.first, pr.second, -1};
            auto it = std::lower_bound(tri.begin(), tri.end(), lo, [](const Tri &x, const Tri &y) {
                if (x.img != y.img) return x.img < y.img;
                if (x.par != y.par) return x.par < y.par;
                return x.e < y.e; });
            long pick = -1;
            for (; it != tri.end() && it->img == pr.first && it->par == pr.second; ++it)
                if (nmc[it->e] == 1) { pick = it->e; break; }       // sorted = key order
            if (pick < 0) missing++; else chosen.push_back(pick);
        }
        if (missing) { fprintf(stderr, "refusal: %ld (image, parent) pairs without a {parent}-only round-0 record\n", missing); exit(3); }
        NPAR += NP; NPAIRS += pairs.size();
        if (PD > 1) printf("  d0 pass %d/%d: %ld candidates, %ld parents, %zu pairs\n", q + 1, PD, NR, NP, pairs.size());
    }
    long NENT = 0;
    for (auto c : seen) NENT += __builtin_popcount(c);
    printf("d0: %ld rung parents (image-local candidates), %ld (image, parent) pairs, %ld distinct parents\n", NRT, NPAIRS, NPAR);
    {
        std::vector<long> ch2 = chosen; psort(ch2, std::less<long>());
        if (std::adjacent_find(ch2.begin(), ch2.end()) != ch2.end()) { fprintf(stderr, "refusal: two d0 records share a key\n"); exit(3); }
    }
    nmc = std::vector<uint8_t>(); seen = std::vector<uint8_t>();
    Requests Q;
    for (long e : chosen) Q.push(T.h1[e], T.h2[e], T.cV(e), T.sigma[e], 1, 0, -1, e, nullptr);
    chosen = std::vector<long>();
    char ex[160];
    snprintf(ex, sizeof ex, ", \"d0_pairs\": %ld, \"d0_parents\": %ld, \"d0_candidate_entries\": %ld", NPAIRS, NPAR, NENT);
    barrier_open("d0", Q, ex);
    long nI = 0; for (long g = 0; g < G.n; g++) nI += G.stat[g] == 3;
    if (G.n != NPAR || nI != NPAR) { fprintf(stderr, "refusal: d0 registered %ld graphs (%ld INHERIT != 0) for %ld parents\n", G.n, nI, NPAR); exit(3); }
}

// ---------------------------------------------------------------- outputs: dataset indices (validation), the emit, the records
long Run::outputs(std::vector<int64_t> &gidx)
{
    gidx.assign(G.n, -1);
    long miss = 0, dup = 0, coll = 0;
    if (nodataset) {   // GR-8b: no loop-L dataset: every graph at -1 - k, k its rank in hash order
        long k = 0;
        for (long g : G.order) gidx[g] = -1 - (k++);
        printf("emit: no loop-%d dataset (cur.none): %ld graphs at -1 .. -%ld in hash order\n", L, G.n, G.n);
    } else {
    std::string fr = gdir + "/cur.rec", fi = gdir + "/cur.idx";
    long NCUR = file_size(fr) / REC;
    if (file_size(fi) != NCUR * 8) { fprintf(stderr, "refusal: cur.idx does not match cur.rec\n"); exit(3); }
    FILE *frec = open_or_die(fr, "rb"), *fidx = open_or_die(fi, "rb");
    clog().call("emit_cur");   // (one call)
    for (long a = 0; a < NCUR;) {
        long b = std::min(NCUR, a + chunk_items(2 * REC + 2 * CODE + 64)), n = b - a;
        std::vector<uint8_t> hr((size_t)n * REC); std::vector<int64_t> hi(n);
        if (fread(hr.data(), REC, n, frec) != (size_t)n || fread(hi.data(), 8, n, fidx) != (size_t)n) { fprintf(stderr, "refusal: cur unreadable\n"); exit(3); }
        device_vector<uint8_t> dr(hr.begin(), hr.end());
        Canonical cc;
        canon_records(dr, n, hmode, false, cc, cnt, E_VAL_REC, E_VAL_REC);
        std::vector<uint64_t> c1 = to_host(cc.h1), c2 = to_host(cc.h2);
        std::vector<long> hit(n);
        hfor(n, [&](long i) { hit[i] = G.find(c1[i], c2[i]); });
        std::vector<long> hi_i, hi_g, ko_i, ko_g;   // GR-8a: hits with a record (codes compared) / key-only (by hash)
        for (long i = 0; i < n; i++) if (hit[i] >= 0) {
            if (G.hasrec(hit[i])) { hi_i.push_back(i); hi_g.push_back(hit[i]); } else { ko_i.push_back(i); ko_g.push_back(hit[i]); }
        }
        long m = hi_i.size();
        if (m) {   // the hits: the graph's code recomputed from its record, compared with the dataset's in full
            std::vector<uint8_t> gr((size_t)m * REC);
            hfor(m, [&](long j) { memcpy(&gr[(size_t)j * REC], G.recp(hi_g[j]), REC); });
            device_vector<uint8_t> dg(gr.begin(), gr.end());
            Canonical gc;
            canon_records(dg, m, hmode, false, gc, cnt, E_VAL_REC, E_VAL_REC);
            device_vector<long> di(hi_i.begin(), hi_i.end());
            device_vector<int> eq(m, 0);
            const uint8_t *x = RAW(gc.code), *y = RAW(cc.code); const long *ip = RAW(di); int *q = RAW(eq);
            thrust::for_each(counting_iterator<long>(0), counting_iterator<long>(m), [=] HD (long j) {
                int e = 1; for (int t = 0; t < CODE && e; t++) e = x[j * CODE + t] == y[ip[j] * CODE + t]; q[j] = e; });
            std::vector<int> he = to_host(eq);
            for (long j = 0; j < m; j++) {
                if (!he[j]) { coll++; continue; }
                if (gidx[hi_g[j]] >= 0) dup++;
                gidx[hi_g[j]] = hi[hi_i[j]];
            }
        }
        for (size_t j = 0; j < ko_i.size(); j++) {
            if (gidx[ko_g[j]] >= 0) dup++;
            gidx[ko_g[j]] = hi[ko_i[j]];
        }
        clog().chunk("emit_cur", n);
        a = b;
    }
    fclose(frec); fclose(fidx);
    if (dup) { fprintf(stderr, "refusal: %ld dataset graphs share a code\n", dup); exit(3); }
    if (coll) { std::vector<int> c = to_host(collide); c[0] += coll; collide = device_vector<int>(c.begin(), c.end()); }
    // non-map graphs (production's digest as identity): their dataset index from the digest
    std::vector<long> nm;
    for (long g = 0; g < G.n; g++) if (G.nonmap(g)) nm.push_back(g);
    if (!nm.empty()) {
        std::vector<uint8_t> in;
        for (long g : nm) { const uint8_t *gr = G.recp(g); in.insert(in.end(), gr + 2, gr + 18); }
        std::vector<uint8_t> o = residue_exec("index", L, in);
        if (o.size() != nm.size() * 8) { fprintf(stderr, "refusal: the digest index returned %zu bytes\n", o.size()); exit(3); }
        for (size_t k = 0; k < nm.size(); k++) memcpy(&gidx[nm[k]], &o[k * 8], 8);
    }
    if (nzonly) {   // GR-7: every graph outside a nonzero-only dataset gets -1 - k (distinct); a nonzero one is missing
        long k = 0;
        for (long g : G.order) {
            if (gidx[g] >= 0) continue;
            gidx[g] = -1 - (k++);
            if (G.dropped[g] || (G.known[g] && G.val[g] == 0)) zero_outside++;
            else miss++;
        }
    } else
        for (long g = 0; g < G.n; g++) miss += gidx[g] < 0;
    printf("emit: %zu non-map graphs indexed by digest%s\n", nm.size(),
           nzonly ? (", " + std::to_string(zero_outside) + " zero graphs outside the nonzero-only dataset").c_str() : "");
    }
    // the emit, sorted by dataset index
    {
        std::vector<long> order(G.n);
        for (long g = 0; g < G.n; g++) order[g] = g;
        psort(order, [&](long x, long y) { return gidx[x] != gidx[y] ? gidx[x] < gidx[y] : x < y; });
        std::vector<uint8_t> buf((size_t)G.n * 24, 0);
        hfor(G.n, [&](long i) {
            long g = order[i]; uint8_t *p = &buf[(size_t)i * 24];
            memcpy(p, &gidx[g], 8); p[8] = G.stat[g]; p[9] = G.dropped[g]; p[10] = G.known[g];
            int32_t bo = G.born[g], va = G.valued[g];
            memcpy(p + 12, &G.val[g], 4); memcpy(p + 16, &bo, 4); memcpy(p + 20, &va, 4); });
        write_file(out + "/emit.bin", buf.data(), buf.size());
        uint8_t h[32];
        res::blake2b(buf.data(), buf.size(), h, 32);
        emit_b2 = hex(h, 32); emit_bytes = buf.size();
    }
    // records.bin from the stream: (nterms, rhsV, rden) then (dataset index, a) per term
    // GR-8h (GR8H_PREREG.md): with --consume-stream, every --consume-block bytes of stream read: records.bin fsynced, the
    // progress file (the BLAKE2b states, the offsets) written atomically, the consumed stream prefix punched; a resume
    // inside the outputs continues from the progress file (checked against this checkpoint in ckpt_resume)
    {
        SR.sync();
        long e0 = 0;
        int64_t pos = 0, so = 0, points = 0;
        res::Blake2b rb(32), sh(16);
        std::vector<int64_t> offs;                   // GR-8b: records.idx, the offset of every RIDX_EVERY-th record
        const bool resumed = RS.have_prog;
        if (resumed) {
            const OutProg &P = RS.prog;
            // (records.bin's prefix was checked against the saved state by ckpt_resume, before any file was changed)
            if (truncate((out + "/records.bin").c_str(), P.rb_bytes)) { perror("records.bin"); exit(3); }
            e0 = P.e_done; pos = P.rb_bytes; so = P.so; rb = P.rb; sh = P.sh; offs = P.offs; points = P.points;
            printf("outputs resumed at record %ld of %ld (stream offset %ld, records.bin %ld bytes, progress point %ld)\n",
                   e0, SR.nrec, (long)so, (long)pos, (long)points);
        }
        FILE *f = open_or_die(SR.path, "rb"), *w = open_or_die(out + "/records.bin", resumed ? "ab" : "wb");
        if (so && fseek(f, so, SEEK_SET)) { fprintf(stderr, "refusal: the stream cannot be read at %ld\n", (long)so); exit(3); }
        const bool consume = consume_block > 0;
        int pf = -1;
        int64_t fsblk = 1 << 20;                     // the file system's block: a punch frees whole blocks only
        if (consume) {
            pf = open(SR.path.c_str(), O_WRONLY);
            if (pf < 0) { perror(SR.path.c_str()); exit(3); }
            struct stat st;
            if (!fstat(pf, &st) && st.st_blksize > 0) fsblk = st.st_blksize;
        }
        int64_t last_punch = 0, last_prog = so;      // (a resume re-punches from 0: punching a hole again is a no-op)
        auto alloc = [](int fd) { struct stat st; return fstat(fd, &st) ? -1L : (long)st.st_blocks * 512; };
        auto kill_out = [&](const char *pt) {
            if (ctl().kill_point == pt && ctl().kill_barrier == points) {
                printf("KILL in the outputs at progress point %ld, point %s\n", (long)points, pt);
                fflush(stdout); fflush(stderr);
                raise(SIGKILL);
            }
        };
        auto progress = [&](long e_done) {
            if (fflush(w) || fsync(fileno(w))) { perror("records.bin"); exit(3); }
            points++;
            kill_out("outw");
            OutProg P;
            memcpy(P.ckpt_tr, RS.ckpt_tr, 16);
            if (RS.seg_done[3] != SR.bytes) { fprintf(stderr, "refusal: the stream's digest does not cover the stream (%ld of %ld)\n", RS.seg_done[3], SR.bytes); exit(3); }
            { res::Blake2b c = RS.seg[3]; c.final(P.stream_b2); }
            P.stream_len = SR.bytes; P.stream_nrec = SR.nrec; P.e_done = e_done; P.so = so; P.rb_bytes = pos; P.points = points;
            P.sh = sh; P.rb = rb; P.offs = offs;
            outprog_write(RS, P);
            kill_out("outp");
            long before = alloc(pf);
            // from the start of the block holding the previous punch's end: a block the earlier punches covered only in
            // part is covered whole once the consumed prefix passes its end (GPFS frees whole blocks)
            int64_t from = last_punch / fsblk * fsblk;
            if (so > from && fallocate(pf, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, from, so - from)) {
                perror("punching the consumed stream (FALLOC_FL_PUNCH_HOLE)"); exit(3);
            }
            last_punch = so; last_prog = so;
            long after = alloc(pf);
            kill_out("outh");
            char c[384];
            snprintf(c, sizeof c, "\"point\": %ld, \"records_done\": %ld, \"stream_offset\": %ld, \"stream_bytes\": %ld, "
                     "\"stream_alloc_before\": %ld, \"stream_alloc_after\": %ld, \"records_bytes\": %ld, \"records_alloc\": %ld, "
                     "\"fs_block\": %ld",
                     (long)points, e_done, (long)so, SR.bytes, before, after, (long)pos, alloc(fileno(w)), (long)fsblk);
            stage("outputs", c);
        };
        std::vector<uint8_t> t, o;
        for (long e = e0; e < SR.nrec; e++) {
            uint8_t h[36];
            if (fread(h, 1, 36, f) != 36) { fprintf(stderr, "refusal: the stream ends at record %ld of %ld\n", e, SR.nrec); exit(3); }
            int32_t nt; memcpy(&nt, h, 4);
            t.resize((size_t)nt * 12);
            if (nt && fread(t.data(), 12, nt, f) != (size_t)nt) { fprintf(stderr, "refusal: the stream ends inside record %ld\n", e); exit(3); }
            if (consume) { sh.update(h, 36); if (nt) sh.update(t.data(), (size_t)nt * 12); }
            so += 36 + 12L * nt;
            o.resize(16 + (size_t)nt * 12);
            memcpy(o.data(), h, 16);
            for (int k = 0; k < nt; k++) {
                int64_t g; memcpy(&g, &t[(size_t)k * 12], 8);
                int64_t gi = gidx[g];
                memcpy(&o[16 + (size_t)k * 12], &gi, 8); memcpy(&o[16 + (size_t)k * 12 + 8], &t[(size_t)k * 12 + 8], 4);
            }
            if (e % RIDX_EVERY == 0) offs.push_back(pos);
            if (fwrite(o.data(), 1, o.size(), w) != o.size()) { perror("records.bin"); exit(3); }
            rb.update(o.data(), o.size());
            pos += (int64_t)o.size();
            if (consume && (so - last_prog >= consume_block || e == SR.nrec - 1)) progress(e + 1);
        }
        uint8_t extra;
        if (fread(&extra, 1, 1, f) == 1) { fprintf(stderr, "refusal: the stream holds bytes past its %ld records\n", SR.nrec); exit(3); }
        fclose(f); fclose(w);
        if (pf >= 0) close(pf);
        uint8_t hh[32];
        rb.final(hh);
        records_b2 = hex(hh, 32); records_bytes = (size_t)pos;
        std::vector<uint8_t> ix(32 + offs.size() * 8);
        int64_t head[3] = {(int64_t)SR.nrec, RIDX_EVERY, (int64_t)offs.size()};
        memcpy(ix.data(), "PLRIDX01", 8); memcpy(&ix[8], head, 24);
        if (!offs.empty()) memcpy(&ix[32], offs.data(), offs.size() * 8);
        write_file(out + "/records.idx", ix.data(), ix.size());
        res::blake2b(ix.data(), ix.size(), hh, 32);
        ridx_b2 = hex(hh, 32); ridx_bytes = ix.size();
    }
    chunk_line("emit");
    return miss;
}

// ---------------------------------------------------------------- GR-4: the injection barrier, the state export
// production's rules per entry (inject.h) and its dry run before any change; then publish and the drain (a solve with
// no new record). A published nonzero graph is undispatched, so Phase P's frontier sweeps it.
void Run::inject(const InjFile &F, bool late)
{
    const char *what = late ? "late inject" : "inject";
    std::vector<uint8_t> code; std::vector<uint64_t> a, b; std::vector<int> bad;
    rec_keys(F.rec.data(), F.n, hmode, code, a, b, bad);
    for (long i = 0; i < F.n; i++)
        if (bad[i]) { fprintf(stderr, "refusal: %s: entry %ld's record %s\n", what, i, bad[i] == 1 ? "does not decode" : "overflows Aut"); exit(3); }
    {   // a hash twice in the file
        std::vector<long> o(F.n);
        for (long i = 0; i < F.n; i++) o[i] = i;
        std::sort(o.begin(), o.end(), [&](long x, long y) { return a[x] != a[y] ? a[x] < a[y] : b[x] < b[y]; });
        for (long i = 1; i < F.n; i++)
            if (a[o[i]] == a[o[i - 1]] && b[o[i]] == b[o[i - 1]]) {
                fprintf(stderr, "refusal: %s: graph %s appears twice in the file\n", what, hex_key(a[o[i]], b[o[i]]).c_str()); exit(3);
            }
    }
    std::vector<long> g(F.n);
    for (long i = 0; i < F.n; i++) g[i] = G.find(a[i], b[i]);
    {   // F7: a held graph's full code, recomputed from its record, against the entry's
        std::vector<long> held;                   // GR-8a: a held dropped map graph is identified by its hash only
        for (long i = 0; i < F.n; i++) if (g[i] >= 0 && G.hasrec(g[i])) held.push_back(i);
        std::vector<uint8_t> gr(held.size() * REC);
        for (size_t j = 0; j < held.size(); j++) memcpy(&gr[j * REC], G.recp(g[held[j]]), REC);
        std::vector<uint8_t> gc; std::vector<uint64_t> x, y; std::vector<int> gb;
        rec_keys(gr.data(), held.size(), hmode, gc, x, y, gb);
        for (size_t j = 0; j < held.size(); j++)
            if (memcmp(&gc[j * CODE], &code[(size_t)held[j] * CODE], CODE)) {
                fprintf(stderr, "refusal: %s: a hash collision at graph %s\n", what, hex_key(a[held[j]], b[held[j]]).c_str()); exit(3);
            }
    }
    InjPlan p = inj_plan(G, A, g, F.V, what);
    if (!p.refusal.empty()) { fprintf(stderr, "refusal: %s\n", p.refusal.c_str()); exit(3); }
    long und0 = select(1).size();
    printf("%s: dry run: %ld pairs, %ld to publish, %ld equal repeats, %ld undiscovered; %ld of %ld parked record(s) closed by it, "
           "every residual 0\n", what, p.pairs, p.publish, p.equal, p.undiscovered, p.closed, p.parked);
    fflush(stdout);
    inj_publish(G, p, barrier);
    char ex[512];
    snprintf(ex, sizeof ex, ", \"inject\": 1, \"late\": %d, \"pairs\": %ld, \"published\": %ld, \"equal_repeats\": %ld, "
                            "\"undiscovered\": %ld, \"parked\": %ld, \"parked_closed\": %ld, \"undetermined_before\": %ld",
             late ? 1 : 0, p.pairs, p.publish, p.equal, p.undiscovered, p.parked, p.closed, und0);
    long pub_nz = 0;
    for (auto &q : p.pub) pub_nz += q.second != 0;
    Requests Q0;
    barrier_open("inj", Q0, ex, pub_nz);
    printf("%s: %ld pairs, %ld published, %ld equal repeats, %ld undiscovered skipped; undetermined %ld -> %zu\n", what, p.pairs,
           p.publish, p.equal, p.undiscovered, und0, select(1).size());
    fflush(stdout);
}

// <out>/export/<kind>/ (GR-8b, PLEXP02): nz.bin (h1, h2, V, slot per nonzero graph), unknown.bin (h1, h2, slot per
// unknown graph), zero.bin (h1, h2, slot per REGISTERED graph valued 0 -- production's registry holds them, at V "0",
// and FV's re-check reads a free unknown valued 0 there), in record-slot order; `slot` indexes the graph's 192-byte
// record in ckpt/recs.seg, whose prefix the export binds by its checkpoint digest (the export comes right after a
// checkpoint). export.json: the counts, the input, the injections, each file's BLAKE2b-256, recs.seg's prefix, and for
// `final` the outputs' BLAKE2b-256.
void Run::export_state(const std::string &kind)
{
    std::string d = out + "/export/" + kind;
    mkdir_p(out + "/export");
    mkdir_p(d);
    std::vector<long> nz, un, zr;
    for (long g = 0; g < G.n; g++) {
        if (G.dropped[g]) continue;
        if (G.known[g] && G.val[g] != 0) nz.push_back(g);
        else if (G.stat[g] == 0 && !G.known[g]) un.push_back(g);
        else if (G.known[g] && G.val[g] == 0) zr.push_back(g);
    }
    for (auto *v : {&nz, &un, &zr}) {
        for (long g : *v)
            if (!G.hasrec(g)) { fprintf(stderr, "refusal: export: registered graph %ld has no record\n", g); exit(3); }
        psort(*v, [&](long x, long y) { return G.ridx[x] < G.ridx[y]; });
    }
    struct Out { std::string name; size_t bytes; std::string b2; int row; } fo[3];
    for (int w = 0; w < 3; w++) {
        const std::vector<long> &ids = w == 0 ? nz : w == 1 ? un : zr;
        int row = w ? 20 : 24;
        std::vector<uint8_t> buf(ids.size() * row);
        hfor(ids.size(), [&](long i) {
            long g = ids[i]; uint8_t *q = &buf[(size_t)i * row];
            memcpy(q, &G.h1[g], 8); memcpy(q + 8, &G.h2[g], 8);
            uint32_t slot = G.ridx[g];
            if (!w) {
                int32_t v = G.val[g];
#ifdef PL_MUTANT_EXPORT_V
                if (i == 0) v += 65536;                // the mutant: one exported value + 1, every digest over it
#endif
                memcpy(q + 16, &v, 4); memcpy(q + 20, &slot, 4);
            } else
                memcpy(q + 16, &slot, 4); });
        fo[w].name = w == 0 ? "nz.bin" : w == 1 ? "unknown.bin" : "zero.bin";
        write_file(d + "/" + fo[w].name, buf.data(), buf.size());
        uint8_t h[32];
        res::blake2b(buf.data(), buf.size(), h, 32);
        fo[w].bytes = buf.size(); fo[w].b2 = hex(h, 32); fo[w].row = row;
    }
    uint8_t fp[16];
    input_fingerprint(P, L, fp);
    std::string rs = RS.dir + "/recs.seg";
    char rpath[PATH_MAX];
    if (!realpath(rs.c_str(), rpath)) { fprintf(stderr, "refusal: export: %s\n", rs.c_str()); exit(3); }
    std::string rdig = seg_digest(RS, 1, G.nrec * (long)REC);
    std::string gdig = seg_digest(RS, 0, G.n * (long)GSEG_ROW);   // GR-8d: graphs.seg binds each graph's (h1, h2) to its slot
    std::string gs = RS.dir + "/graphs.seg";
    char gpath[PATH_MAX];
    if (!realpath(gs.c_str(), gpath)) { fprintf(stderr, "refusal: export: %s\n", gs.c_str()); exit(3); }
    std::string js;
    char tmp[4096];
    snprintf(tmp, sizeof tmp, "{\n \"format\": \"PLEXP02\", \"L\": %d, \"kind\": \"%s\", \"barriers\": %d, \"n_nonzero\": %zu, \"n_unknown\": %zu, "
                              "\"n_zero\": %zu, \"n_registered\": %ld, \"n_discovered\": %ld,\n \"input_fingerprint\": \"%s\", \"g3dir\": \"%s\", "
                              "\"build\": \"%s\", \"backend\": \"%s\", \"dataset\": \"%s\",\n",
             L, kind.c_str(), barrier, nz.size(), un.size(), zr.size(), n_registered(), G.n, hex(fp, 16).c_str(), gdir.c_str(),
             PL_SOURCE_ID, BACKEND, nodataset ? "none" : nzonly ? "nonzero" : "full");
    js += tmp;
    snprintf(tmp, sizeof tmp, " \"inject\": {\"flags\": %d, \"early\": \"%s\", \"late\": \"%s\"}, \"nzprev_fingerprint\": \"%s\", "
                              "\"sweep_sample\": %ld,\n \"order\": \"slot\", \"recs_seg\": {\"path\": \"%s\", \"rows\": %ld, \"bytes\": %ld, "
                              "\"blake2b128\": \"%s\"},\n \"graphs_seg\": {\"path\": \"%s\", \"rows\": %ld, \"bytes\": %ld, \"row\": %d, "
                              "\"blake2b128\": \"%s\"},\n",
             RS.inj_flags, (RS.inj_flags & (INJ_EARLY | INJ_EARLY_DONE)) ? hex(RS.inj_early, 32).c_str() : "",
             (RS.inj_flags & INJ_LATE_DONE) ? hex(RS.inj_late, 32).c_str() : "", hex(RS.nzfp, 16).c_str(), sweep_sample, rpath,
             G.nrec, G.nrec * (long)REC, rdig.c_str(), gpath, G.n, G.n * (long)GSEG_ROW, GSEG_ROW, gdig.c_str());
    js += tmp;
    snprintf(tmp, sizeof tmp, " \"files\": {\"nz.bin\": {\"bytes\": %zu, \"blake2b256\": \"%s\", \"row\": %d}, "
                              "\"unknown.bin\": {\"bytes\": %zu, \"blake2b256\": \"%s\", \"row\": %d}, "
                              "\"zero.bin\": {\"bytes\": %zu, \"blake2b256\": \"%s\", \"row\": %d}}",
             fo[0].bytes, fo[0].b2.c_str(), fo[0].row, fo[1].bytes, fo[1].b2.c_str(), fo[1].row, fo[2].bytes, fo[2].b2.c_str(), fo[2].row);
    js += tmp;
    if (kind == "final") {
        if (emit_b2.empty() || records_b2.empty()) { fprintf(stderr, "refusal: the final export comes after the outputs\n"); exit(3); }
        snprintf(tmp, sizeof tmp, ",\n \"outputs\": {\"emit.bin\": {\"bytes\": %zu, \"blake2b256\": \"%s\"}, "
                                  "\"records.bin\": {\"bytes\": %zu, \"blake2b256\": \"%s\"}, \"records.idx\": {\"bytes\": %zu, \"blake2b256\": \"%s\"}}",
                 emit_bytes, emit_b2.c_str(), records_bytes, records_b2.c_str(), ridx_bytes, ridx_b2.c_str());
        js += tmp;
    }
    js += "\n}\n";
    write_file(d + "/export.json", (const uint8_t *)js.data(), js.size());
    if (kind == "final") {
        uint8_t h[32];
        res::blake2b((const uint8_t *)js.data(), js.size(), h, 32);
        export_final_b2 = hex(h, 32);
    }
    printf("export %s: %zu nonzero, %zu unknown, %zu registered zero -> %s (recs.seg %ld records, %s)\n", kind.c_str(), nz.size(),
           un.size(), zr.size(), d.c_str(), G.nrec, rdig.c_str());
}

// ---------------------------------------------------------------- main
static void usage()
{
    fprintf(stderr, "usage: plrun <g3dir> <L> <outdir> [--chunk-budget=<size>] [--device-cap=<size>] [--test-passes=<P>]\n"
                    "             [--resume] [--no-checkpoint] [--stop-after=<barrier>|D|S|P] [--kill-at=<barrier>:<open|stream|ckpt>]\n"
                    "             [--export] [--inject-values=<file>] [--late-inject=<file>]\n"
                    "             [--test-passes=<P>|auto] [--test-budget=<size>] [--d0-passes=<P>|auto] [--sweep-sample=<k>]\n"
                    "             [--open-spill=<size>] [--solve-stream=<terms>] [--solve-block=<size>] [--req-spill=<rows>]\n"
                    "             [--stop-file=<path>] [--drop-stream] [--consume-stream [--consume-block=<size>]]\n"
                    "             [--resume-build=<sha>]\n");
    exit(2);
}

// ---------------------------------------------------------------- a stop request
// GR-8g (GR8G_PREREG.md §1): SIGUSR1 or SIGTERM, or --stop-file, asks for a stop at the next checkpoint (STOPPED, exit
// 0, the lock released); the handler only records the signal
static volatile sig_atomic_t g_stop_signal = 0;
extern "C" void pl_on_stop_signal(int sig) { if (!g_stop_signal) g_stop_signal = sig; }
inline void install_stop_handlers()
{
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = pl_on_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    sigaction(SIGUSR1, &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
}

// ---------------------------------------------------------------- the run lock
// GR-8f (GR8F_PREREG.md): <out>/ckpt/plrun.lock, created O_EXCL before anything is written in ckpt/; an existing lock is
// a refusal naming its holder -- never stolen; released on every exit this process controls, and only if the path still
// names the inode it created; a killed process leaves it for a human to remove
struct RunLock { std::string path; dev_t dev = 0; ino_t ino = 0; bool held = false; };
inline RunLock &run_lock() { static RunLock l; return l; }
inline void run_lock_release()
{
    RunLock &l = run_lock();
    if (!l.held) return;
    l.held = false;
    struct stat st;
    if (stat(l.path.c_str(), &st) == 0 && st.st_dev == l.dev && st.st_ino == l.ino) unlink(l.path.c_str());
}
inline std::string lock_field(const std::string &txt, const char *key)
{
    std::string k = std::string("\n") + key + "=";
    size_t i = ("\n" + txt).find(k);
    if (i == std::string::npos) return "";
    size_t a = i + k.size() - 1, b = txt.find('\n', a);
    return txt.substr(a, b == std::string::npos ? std::string::npos : b - a);
}
inline void run_lock_take(const std::string &cdir, int argc, char **argv)
{
    RunLock &l = run_lock();
    l.path = cdir + "/plrun.lock";
    char host[256] = {0};
    gethostname(host, sizeof host - 1);
    int fd = open(l.path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0644);
    if (fd < 0) {
        if (errno != EEXIST) { perror(l.path.c_str()); exit(3); }
        std::string txt, unreadable;                  // GR-8g: an unreadable lock is a refusal too, with its reason
        int rfd = open(l.path.c_str(), O_RDONLY);
        if (rfd < 0) unreadable = strerror(errno);
        else {
            char buf[4096];
            ssize_t k;
            while ((k = read(rfd, buf, sizeof buf)) > 0) txt.append(buf, k);
            close(rfd);
        }
        std::string h = lock_field(txt, "host"), pid = lock_field(txt, "pid");
        char *end = nullptr;
        long pidv = pid.empty() ? 0 : strtol(pid.c_str(), &end, 10);
        bool pid_ok = !pid.empty() && end && *end == 0 && pidv > 0;   // GR-8g: a positive integer, or unreadable
        std::string alive;
        if (!unreadable.empty()) alive = "the lock cannot be read (" + unreadable + "): its holder cannot be told";
        else if (h.empty() || !pid_ok) alive = "the lock is unreadable or partly written: its holder cannot be told";
        else if (h != host) alive = "the holder ran on another host (" + h + "): whether it is alive cannot be told from here";
        else if (kill((pid_t)pidv, 0) == 0 || errno == EPERM)
            alive = "a process with pid " + pid + " IS ALIVE on this host (pid reuse is possible: check it)";
        else alive = "no process with pid " + pid + " on this host: the holder is dead (killed, timed out or crashed)";
        std::string job = lock_field(txt, "job");
        std::string how = job.empty() || job == "none" ? "ps -p " + pid + " on " + h : "sacct -j " + job + ", ps -p " + pid + " on " + h;
        fprintf(stderr, "refusal: %s exists -- another plrun holds this run directory, or a killed one left its lock\n"
                        "  holder: host %s, pid %s, job %s, started %s\n  %s\n"
                        "  check the holder (%s); once it is known to be dead: rm %s\n",
                l.path.c_str(), h.c_str(), pid.c_str(), job.c_str(), lock_field(txt, "start").c_str(), alive.c_str(),
                how.c_str(), l.path.c_str());
        exit(3);
    }
    char when[64];
    time_t now = time(nullptr);
    strftime(when, sizeof when, "%Y-%m-%dT%H:%M:%S%z", localtime(&now));
    const char *job = getenv("SLURM_JOB_ID");
    std::string txt = std::string("host=") + host + "\npid=" + std::to_string(getpid()) + "\njob=" + (job ? job : "none") +
                      "\nstart=" + when + "\ncmd=";
    for (int i = 0; i < argc; i++) txt += (i ? " " : "") + std::string(argv[i]);
    txt += "\n";
    struct stat st;
#ifdef PL_MUTANT_LOCK_WRITE_FAIL
    close(fd);                                       // the mutant: the write below fails (EBADF)
#endif
    if (write(fd, txt.data(), txt.size()) != (ssize_t)txt.size() || fsync(fd) || fstat(fd, &st)) {
        int e = errno;
        unlink(l.path.c_str());                      // GR-8g: this process's own, partly written lock
        fprintf(stderr, "refusal: %s: the lock could not be written (%s); removed\n", l.path.c_str(), strerror(e));
        exit(3);
    }
    close(fd);
    l.dev = st.st_dev; l.ino = st.st_ino; l.held = true;
    atexit(run_lock_release);
}

int main(int argc, char **argv)
{
    if (argc < 4) usage();
    pl_device_init();
    Run U;
    U.gdir = argv[1]; U.L = atoi(argv[2]); U.out = argv[3];
    bool resume = false, ckpt_on = true, do_export = false, d0_set = false;
    long stop_after = -1;
    std::string stop_file;                        // GR-8g: a stop request by file
    bool drop_stream = false;                     // GR-8g: delete the record stream after RUN END's outputs
    long consume_block = -1;                      // GR-8h: --consume-stream's block (-1: off; --consume-block sets it)
    bool consume = false;
    char stop_named = 0;                         // GR-4: 'D', 'S' or 'P'
    InjFile early, late;
    size_t budget = 0, cap = 0;
    for (int i = 4; i < argc; i++) {
        std::string a = argv[i];
        auto val = [&](const char *k) { return a.substr(strlen(k)); };
        if (a.rfind("--chunk-budget=", 0) == 0) budget = parse_bytes(val("--chunk-budget="));
        else if (a.rfind("--device-cap=", 0) == 0) cap = parse_bytes(val("--device-cap="));
        else if (a == "--test-passes=auto") U.passes = 0;
        else if (a.rfind("--test-passes=", 0) == 0) { U.passes = atoi(val("--test-passes=").c_str()); if (U.passes < 1) usage(); }
        else if (a.rfind("--test-budget=", 0) == 0) U.test_budget = parse_bytes(val("--test-budget="));
        else if (a == "--d0-passes=auto") { U.d0_passes = 0; d0_set = true; }
        else if (a.rfind("--d0-passes=", 0) == 0) { U.d0_passes = atoi(val("--d0-passes=").c_str()); d0_set = true; if (U.d0_passes < 1) usage(); }
        else if (a == "--resume") resume = true;
        else if (a == "--no-checkpoint") ckpt_on = false;
        else if (a == "--stop-after=D" || a == "--stop-after=S" || a == "--stop-after=P") stop_named = a.back();
        else if (a.rfind("--stop-after=", 0) == 0) stop_after = atol(val("--stop-after=").c_str());
        else if (a.rfind("--stop-file=", 0) == 0) stop_file = val("--stop-file=");
        else if (a.rfind("--resume-build=", 0) == 0) resume_build() = val("--resume-build=");   // GR-8i
        else if (a == "--drop-stream") drop_stream = true;
        else if (a == "--consume-stream") consume = true;                                      // GR-8h
        else if (a.rfind("--consume-block=", 0) == 0) consume_block = parse_bytes(val("--consume-block="));
        else if (a == "--export") do_export = true;
        else if (a.rfind("--sweep-sample=", 0) == 0) { U.sweep_sample = atol(val("--sweep-sample=").c_str()); if (U.sweep_sample < 1) usage(); }
        else if (a.rfind("--open-spill=", 0) == 0) ctl().spill_limit = parse_bytes(val("--open-spill="));   // GR-8d
        else if (a.rfind("--solve-stream=", 0) == 0) ctl().solve_stream_terms = atol(val("--solve-stream=").c_str());
        else if (a.rfind("--solve-block=", 0) == 0) ctl().solve_block_bytes = parse_bytes(val("--solve-block="));
        else if (a.rfind("--req-spill=", 0) == 0) ctl().req_spill_rows = atol(val("--req-spill=").c_str());
        else if (a.rfind("--inject-values=", 0) == 0) early = inj_read(val("--inject-values="));
        else if (a.rfind("--late-inject=", 0) == 0) late = inj_read(val("--late-inject="));
        else if (a.rfind("--kill-at=", 0) == 0) {
            std::string s = val("--kill-at=");
            size_t c = s.find(':');
            if (c == std::string::npos) usage();
            ctl().kill_barrier = atoi(s.substr(0, c).c_str()); ctl().kill_point = s.substr(c + 1);
            if (ctl().kill_point != "open" && ctl().kill_point != "stream" && ctl().kill_point != "ckpt" &&
                ctl().kill_point != "outw" && ctl().kill_point != "outp" && ctl().kill_point != "outh") usage();   // GR-8h
        } else usage();
    }
    if (!d0_set) U.d0_passes = U.passes == 0 ? 0 : 1;     // GR-8a: d0's passes follow --test-passes=auto unless given
    if (resume && !ckpt_on) usage();
    if (stop_named && !ckpt_on) usage();
    if (consume_block > 0 && !consume) usage();   // (--consume-block without --consume-stream)
    if (consume && !ckpt_on) usage();             // (the progress binds the checkpoint's stream digest)
    U.consume_block = consume ? (consume_block > 0 ? consume_block : (4L << 30)) : 0;
    if (do_export && !ckpt_on) usage();               // GR-8b: the export binds recs.seg's checkpointed prefix
    if (late.on && !resume) { fprintf(stderr, "refusal: --late-inject comes on a --resume, at Phase P's entry\n"); exit(3); }
    if (late.on && early.on) { fprintf(stderr, "refusal: one injection per run (--inject-values and --late-inject)\n"); exit(3); }
    if (cap) device_cap(cap);
#ifdef __CUDACC__
    if (!budget) { size_t fr = 0, tot = 0; cudaMemGetInfo(&fr, &tot); budget = fr / 4; }
#else
    if (!budget) budget = (size_t)8 << 30;
#endif
    clog().budget = budget;
    if (!U.test_budget) U.test_budget = 4 * budget;
    printf("plrun %s L=%d: chunk budget %zu bytes, device cap %zu, test passes %s, test budget %zu, d0 passes %s, build %s%s%s\n", BACKEND,
           U.L, budget, cap, U.passes ? std::to_string(U.passes).c_str() : "auto", U.test_budget,
           U.d0_passes ? std::to_string(U.d0_passes).c_str() : "auto", PL_SOURCE_ID, resume ? ", RESUME" : "",
           U.sweep_sample ? (", SWEEP SAMPLE " + std::to_string(U.sweep_sample) + " (a test hook)").c_str() : "");
    mkdir_p(U.out);
    std::string cdir = U.out + "/ckpt";
    mkdir_p(cdir);
    run_lock_take(cdir, argc, argv);              // GR-8f: before anything is written in ckpt/
    install_stop_handlers();                      // GR-8g: SIGUSR1 / SIGTERM ask for a stop at the next checkpoint
    U.sys_prev = sys_now();                       // GR-8g: the counters' baseline
    U.sampler.start();                            // GR-8d2: the anonymous memory's high-water mark
    {   // GR-8d2 (GR8D2_PREREG.md §5): an earlier process's spill files -- no checkpoint names them
        long nrm = 0, brm = 0;
        if (DIR *dd = opendir(cdir.c_str())) {
            std::vector<std::string> stale;
            while (dirent *de = readdir(dd)) {
                std::string f = de->d_name;
                bool req = f.size() > 10 && !f.compare(0, 4, "req.") && !f.compare(f.size() - 6, 6, ".spill");
                if (f == "open.spill" || req) stale.push_back(f);
            }
            closedir(dd);
            for (const std::string &f : stale) {
                brm += std::max(0L, file_size(cdir + "/" + f));
                if (unlink((cdir + "/" + f).c_str())) { perror((cdir + "/" + f).c_str()); exit(3); }
                nrm++;
            }
        }
        if (nrm) printf("removed %ld stale spill files of an earlier process (%ld bytes) from %s\n", nrm, brm, cdir.c_str());
    }
    {   // GR-3b: the native residue pass's inputs -- the nonzero loop-(L-1) table and the directory of loop_<L>.idx
        const char *nz = getenv("PL_NZPREV"), *pd = getenv("PL_PACKED_DIR");
        std::string nzp = nz ? nz : U.gdir + "/nzprev.bin";
        res_configure(nzp, pd ? pd : "");
        file_b2(nzp, U.RS.nzfp);                  // GR-7: its identity (the checkpoint, the export, the summary)
    }
    U.nzonly = file_size(U.gdir + "/cur.nonzero") >= 0;
    U.nodataset = file_size(U.gdir + "/cur.none") >= 0;   // GR-8b
    if (U.nodataset && (U.nzonly || file_size(U.gdir + "/cur.rec") >= 0)) {
        fprintf(stderr, "refusal: %s has cur.none beside a dataset (cur.rec / cur.nonzero)\n", U.gdir.c_str()); exit(3);
    }
    U.RS.sweep_sample = U.sweep_sample;
    U.cnt.assign(NERR, 0); U.collide.assign(1, 0);
    U.P.rec = slurp(U.gdir + "/prev.rec");
    std::vector<uint8_t> pv = slurp(U.gdir + "/prev.val");
    U.P.n = U.P.rec.size() / REC;
    U.P.val.assign((int32_t *)pv.data(), (int32_t *)pv.data() + U.P.n);
    pl_sync();
    U.t0 = pl_now();
    build_lt(U.P, U.hmode, U.LT, U.cnt, U.collide);
    build_r0(U.P, U.hmode, U.T, U.cnt, U.collide, cdir + "/r0side.bin");   // GR-8d2: (u, w1, w2) in a side file, mapped
    printf("round-0 keys %ld | %.1f s\n", U.T.n, U.wall());
    U.RS.L = U.L; U.RS.dir = cdir; U.RS.G = &U.G; U.RS.O = &U.O; U.RS.T = &U.T; U.RS.A = &U.A; U.RS.SR = &U.SR; U.RS.P = &U.P;
    U.RS.log_path = U.out + "/barriers.jsonl";
    Step at;
    if (resume) {
        // GR-4: the injections a resume may take (GR4_PREREG.md §3), refused before any file is truncated
        auto accept = [&](const CkptHead &h) {
            bool eid = h.inj_flags & INJ_EARLY;
            if (eid && !early.on) { fprintf(stderr, "refusal: the run was started with --inject-values; resume it with the same file\n"); exit(3); }
            if (!eid && early.on) { fprintf(stderr, "refusal: the run was started without --inject-values (it is part of the run identity)\n"); exit(3); }
            if (eid && memcmp(h.inj_early, early.id, 32)) { fprintf(stderr, "refusal: --inject-values=%s is not the file the run was started with\n", early.path.c_str()); exit(3); }
            if (!late.on) return;
            if (eid) { fprintf(stderr, "refusal: one injection per run: the run holds an --inject-values\n"); exit(3); }
            if (h.inj_flags & INJ_LATE_DONE) {
                if (memcmp(h.inj_late, late.id, 32)) { fprintf(stderr, "refusal: --late-inject=%s is not the file the run's late injection consumed\n", late.path.c_str()); exit(3); }
                printf("late inject: already done with this file (adopted)\n");
                return;
            }
            bool past = h.at.step > ST_LINJ || (h.at.step == ST_DET && h.at.pre[0]);
            if (past) { fprintf(stderr, "refusal: a late injection comes before Phase P; this run's checkpoint is past Phase P's entry\n"); exit(3); }
        };
        CkptHead h = ckpt_resume(U.RS, U.cnt, U.collide, accept);
        U.log = open_or_die(U.RS.log_path, "ab");
        fseek(U.log, 0, SEEK_END);
        U.RS.log = U.log;
        at = h.at; U.barrier = h.barrier; U.opened = h.opened; U.last_new_nz = h.last_new_nz; U.last_new_unknown = h.last_new_unknown;
        U.elapsed0 = h.elapsed;
        U.RS.audit_failed = h.audit_failed;
        U.clf = open_or_die(U.out + "/chunks.jsonl", "a");
        fprintf(U.clf, "{\"tag\": \"resume\", \"barrier\": %d}\n", U.barrier);
    } else {
        if (early.on) { U.RS.inj_flags = INJ_EARLY; memcpy(U.RS.inj_early, early.id, 32); }
        U.log = open_or_die(U.RS.log_path, "w");
        U.RS.log = U.log;
        U.SR.open_new(cdir + "/records.seg");
        for (const char *f : {"/graphs.seg", "/recs.seg", "/opened.seg"}) { FILE *x = open_or_die(cdir + f, "wb"); fclose(x); }
        unlink((cdir + "/outputs.prog").c_str());   // GR-8h (the review's finding 1): an earlier run's progress file
        U.clf = open_or_die(U.out + "/chunks.jsonl", "w");
    }
    U.O.seg = open_or_die(cdir + "/opened.seg", "ab");   // GR-8d: the opened keys go to opened.seg as they are added
    ctl().spill_dir = cdir;                              // GR-8d: the open's slot spill (open.spill) lives beside it
    static Run *the_run = &U;                          // GR-8d: plstate's stage lines go to this run's chunk log
    the_run = &U;
    ctl().stage = [](const char *n, const std::string &c) { the_run->stage(n, c); };
    U.chunk_line("setup");
    long audit_failed = 0, miss = 0;
    std::vector<int64_t> gidx;
    double total = 0;
    while (at.step != ST_DONE) {
        bool changed = false;
        if ((stop_named == 'D' && at.step == ST_INJ) || (stop_named == 'S' && at.step == ST_LINJ) || (stop_named == 'P' && at.step == ST_AUDIT)) {
            ckpt_write(U.RS, at, U.barrier, U.opened, U.last_new_nz, U.last_new_unknown, U.cnt, U.collide, U.wall());
            U.export_state(std::string(1, stop_named));
            printf("P(L) STOPPED after %c: %zu undetermined (resume with --resume)\n", stop_named, U.select(1).size());
            fflush(stdout);
            return 0;
        }
        switch (at.step) {
        case ST_D0: U.d0(); at.step = ST_R0; changed = true; break;
        case ST_R0: U.r0(); at.step = ST_SWEEP; at.s = 1; changed = true; break;
        case ST_SWEEP: {
            bool zw;
            std::string tag = "s" + std::to_string(at.s);
            std::vector<long> drv = U.select(0);
            if (U.sweep_sample > 0 && (long)drv.size() > U.sweep_sample) {   // GR-8b: the test hook
                HGraphs &G = U.G;
                psort(drv, [&](long x, long y) { return G.h1[x] != G.h1[y] ? G.h1[x] < G.h1[y] : (G.h2[x] != G.h2[y] ? G.h2[x] < G.h2[y] : x < y); });
                drv.resize(U.sweep_sample);
                std::sort(drv.begin(), drv.end());       // back to id order, as select gives it
                printf("  sweep sample: %zu of the undispatched nonzero graphs\n", drv.size());
            }
            U.sweep(tag.c_str(), drv, &zw);
            if (U.last_new_nz == 0 && U.last_new_unknown == 0) at.step = ST_DEND; else at.s++;
            changed = true;
            break;
        }
        case ST_DEND: {
            long und = U.select(1).size(), nz = U.select(2).size();
            fprintf(U.log, "{\"tag\": \"phase_d_end\", \"undetermined\": %ld, \"nonzero\": %ld, \"registered\": %ld, \"opened\": %ld}\n",
                    und, nz, U.n_registered(), U.opened);
            fflush(U.log);
            printf("Phase D end: undetermined %ld, nonzero %ld, registered %ld, opened %ld\n", und, nz, U.n_registered(), U.opened);
            at.step = ST_INJ;
            break;
        }
        case ST_INJ:                                  // GR-4: --inject-values at Phase S's entry
            if (early.on && !(U.RS.inj_flags & INJ_EARLY_DONE)) {
                U.inject(early, false);
                U.RS.inj_flags |= INJ_EARLY_DONE;
                changed = true;
            }
            at.step = ST_DET; at.r = 1; at.pre[0] = 0;
            break;
        case ST_DET: {
            int k = U.det_round(at.pre, at.r);
            if (k == DET_CONT) { at.r++; changed = true; break; }
            if (k == DET_ELIM) changed = true;
            if (at.pre[0] == 0) { at.pr = 1; at.step = ST_LINJ; } else { at.pr++; at.step = ST_PS; }
            break;
        }
        case ST_LINJ:                                 // GR-4: --late-inject at Phase P's entry (l13_memory LI)
            if (late.on && !(U.RS.inj_flags & INJ_LATE_DONE)) {
                U.inject(late, true);
                U.RS.inj_flags |= INJ_LATE_DONE;
                memcpy(U.RS.inj_late, late.id, 32);
                changed = true;
            }
            at.step = ST_PS;
            break;
        case ST_PS: {
            std::vector<long> fr = U.select(0);
            if (fr.empty()) {
                fprintf(U.log, "{\"tag\": \"p%d-empty\"}\n", at.pr); fflush(U.log);
                printf("Phase P: empty frontier\n");
                at.step = ST_AUDIT;
                break;
            }
            bool zw;
            std::string tag = "p" + std::to_string(at.pr);
            U.sweep(tag.c_str(), fr, &zw);
            changed = true;
            if (zw) at.step = ST_AUDIT;
            else { at.step = ST_DET; at.r = 1; snprintf(at.pre, sizeof at.pre, "p%d", at.pr); }
            break;
        }
        case ST_AUDIT:
            if (!U.select(1).empty()) {
                fprintf(stderr, "refusal: %zu unknowns after Phase P. The route (GR4_PREREG.md): rerun to --stop-after=S, value them with the "
                                "triangle closure (harness/gr4_adapt.py run, scripts/triangle_closure.py --run=<it> --free-from=<it>, "
                                "gr4_adapt.py inject), then --resume --late-inject=<file>\n", U.select(1).size());
                exit(3);
            }
            audit_failed = U.audit();
            U.RS.audit_failed = audit_failed;
            total = U.wall();
            at.step = ST_OUTPUT;
            changed = true;                           // GR-8b: a checkpoint after the audit (the export's records on disk)
            break;
        case ST_OUTPUT:
            audit_failed = U.RS.audit_failed;         // (a resume at the outputs takes the audit's count from the checkpoint)
            if (!total) total = U.wall();
            miss = U.outputs(gidx);
            if (do_export) U.export_state("final");
            at.step = ST_DONE;
            break;
        }
        if (changed && ckpt_on) {
            ckpt_write(U.RS, at, U.barrier, U.opened, U.last_new_nz, U.last_new_unknown, U.cnt, U.collide, U.wall());
            U.stage("ckpt", "");
            if (stop_after >= 0 && U.barrier - 1 == stop_after) {
                printf("P(L) STOPPED after barrier %ld (resume with --resume)\n", stop_after);
                fflush(stdout);
                return 0;
            }
            // GR-8g: a stop request (a signal, or the stop file) is honoured here, at a checkpoint
            std::string why = g_stop_signal ? std::string("signal ") + strsignal(g_stop_signal)
                                            : (!stop_file.empty() && file_size(stop_file) >= 0 ? "the stop file " + stop_file : "");
            if (!why.empty()) {
                printf("P(L) STOPPED at a stop request (%s) after barrier %d (resume with --resume%s)\n", why.c_str(),
                       U.barrier - 1, g_stop_signal ? "" : ", after removing the stop file");
                fflush(stdout);
                return 0;
            }
        }
    }
    if (!ckpt_on && (g_stop_signal || (!stop_file.empty() && file_size(stop_file) >= 0)))
        printf("stop request ignored (%s): --no-checkpoint leaves no checkpoint to resume from\n",
               g_stop_signal ? strsignal(g_stop_signal) : "the stop file");
    std::vector<ull> hc = to_host(U.cnt); std::vector<int> hcol = to_host(U.collide);
    ull errs = 0; for (int k = 0; k < NERR; k++) errs += hc[k];
    long nnz = U.select(2).size();
    FILE *js = open_or_die(U.out + "/summary.json", "w");
    fprintf(js, "{\n \"backend\": \"%s\", \"L\": %d, \"barriers\": %d, \"opened\": %ld, \"registered\": %ld, \"discovered\": %ld, "
                "\"nonzero\": %ld, \"records\": %ld, \"graphs_not_in_dataset\": %ld, \"audit_failed\": %ld, \"hash_collisions\": %d, "
                "\"errors\": [", BACKEND, U.L, U.barrier, U.opened, U.n_registered(), U.G.n, nnz, U.SR.nrec, miss, audit_failed, hcol[0]);
    for (int k = 0; k < NERR; k++) fprintf(js, "%llu%s", hc[k], k < NERR - 1 ? ", " : "");
    fprintf(js, "],\n \"dataset\": \"%s\", \"zero_graphs_outside_dataset\": %ld, \"nzprev_fingerprint\": \"%s\",",
            U.nodataset ? "none" : U.nzonly ? "nonzero" : "full", U.zero_outside, hex(U.RS.nzfp, 16).c_str());
    // GR-8b: the outputs' digests and the final export's, bound here (the certification binds this file)
    fprintf(js, "\n \"outputs\": {\"emit.bin\": {\"bytes\": %zu, \"blake2b256\": \"%s\"}, \"records.bin\": {\"bytes\": %zu, "
                "\"blake2b256\": \"%s\"}, \"records.idx\": {\"bytes\": %zu, \"blake2b256\": \"%s\"}},\n \"export_final\": %s%s%s, "
                "\"sweep_sample\": %ld,",
            U.emit_bytes, U.emit_b2.c_str(), U.records_bytes, U.records_b2.c_str(), U.ridx_bytes, U.ridx_b2.c_str(),
            U.export_final_b2.empty() ? "null" : "{\"export.json_blake2b256\": \"", U.export_final_b2.c_str(),
            U.export_final_b2.empty() ? "" : "\"}", U.sweep_sample);
    fprintf(js, "\n \"residue_pass\": {\"mode\": \"%s\", \"calls\": %ld, \"seconds\": %.4f},\n \"chunk_budget\": %zu, \"device_cap\": %zu, "
                "\"test_passes\": %d, \"device_peak\": %zu, \"resumed\": %s, \"build\": \"%s\",\n \"seconds_total\": %.2f\n}\n",
            getenv("PL_RESIDUE_PY") && *getenv("PL_RESIDUE_PY") && strcmp(getenv("PL_RESIDUE_PY"), "0") ? "python" : "native",
            residue_times().calls, residue_times().seconds, budget, cap, U.passes, clog().dev_peak, resume ? "true" : "false",
            PL_SOURCE_ID, total);
    fclose(js);
    fclose(U.log); fclose(U.clf);
    if (drop_stream) {                            // GR-8g: the record stream is dead after the outputs (GR8G_PREREG.md §3)
        U.SR.close();
        if (unlink((cdir + "/records.seg").c_str())) { perror((cdir + "/records.seg").c_str()); return 3; }
        printf("dropped the record stream %s/records.seg (--drop-stream): this run directory can no longer be resumed\n", cdir.c_str());
    }
    printf("%s L=%d: %d barriers, opened %ld, registered %ld, discovered %ld, nonzero %ld, not in dataset %ld, errors %llu, "
           "collisions %d, audit failed %ld | %.1f s\n", BACKEND, U.L, U.barrier, U.opened, U.n_registered(), U.G.n, nnz, miss,
           errs, hcol[0], audit_failed, total);
    printf("residue pass: %ld calls, %.3f s\n", residue_times().calls, residue_times().seconds);
    printf("P(L) RUN END\n");
    return (errs || hcol[0] || audit_failed || miss) ? 1 : 0;
}
